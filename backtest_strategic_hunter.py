import requests
import time
from datetime import datetime, timedelta
import pandas as pd
import os
import jwt
import uuid
import json
from google import genai
from google.genai import types

# --- CONFIGURATION & CREDENTIALS ---
COINBASE_API_KEY = os.environ.get("COINBASE_API_KEY")
COINBASE_API_SECRET = os.environ.get("COINBASE_API_SECRET")
GCP_PROJECT = os.environ.get("GCP_PROJECT")
GCP_LOCATION = os.environ.get("GCP_LOCATION")
PRODUCT_ID = "BTC-USD"
START_DATE_STR = "2025-03-01"
END_DATE_STR = "2025-05-24"

# --- Gemini on Vertex AI Logic ---
def get_gemini_recommendation(client, date_str):
    print(f"  - Asking Gemini w/ Search for analysis on {date_str}...")
    model_name = "gemini-2.5-pro"
    prompt = f"""
    You are "AI Mastermind," an expert financial analyst specializing in cryptocurrency macro trends.
    Your task is to analyze the market for Bitcoin (BTC) for the date: {date_str}.

    Use Google Search to access real-time information, news, and sentiment leading up to this date to inform your analysis.

    Based on your analysis, determine the overall market regime and recommend the single best hour (in UTC, from 0 to 23) to execute a dollar-cost averaging (DCA) buy.

    The regimes are:
    - "BEAR_MARKET": High conviction of a downtrend. Good time for larger buys.
    - "BULL_MARKET": High conviction of an uptrend. Good time for smaller, momentum-tracking buys.
    - "SIDEWAYS_UNCERTAIN": Low conviction, choppy, or sideways market. Medium-sized buys are appropriate.

    Return your response as a single, clean JSON object with no other text or formatting.
    Example: {{"regime": "BEAR_MARKET", "hour": 22}}
    """
    try:
        grounding_tool = types.Tool(google_search=types.GoogleSearch())
        response = client.generate_content(
            model=f"publishers/google/models/{model_name}",
            contents=prompt,
            generation_config=types.GenerateContentConfig(tools=[grounding_tool])
        )
        json_str = response.text.strip().replace('```json', '').replace('```', '')
        recommendation = json.loads(json_str)
        if 'regime' in recommendation and 'hour' in recommendation:
            return recommendation
        else:
            print("  - Gemini response was invalid. Defaulting to SIDEWAYS.")
            return {"regime": "SIDEWAYS_UNCERTAIN", "hour": 12}
    except Exception as e:
        print(f"  - Error calling Gemini on Vertex AI: {e}. Defaulting to SIDEWAYS.")
        return {"regime": "SIDEWAYS_UNCERTAIN", "hour": 12}

def determine_buy_amount(regime):
    if regime == "BEAR_MARKET": return 300.00
    if regime == "SIDEWAYS_UNCERTAIN": return 150.00
    if regime == "BULL_MARKET": return 100.00
    return 0.00

# --- Coinbase API and Backtesting Logic ---
# UPDATED: The function now accepts credentials as arguments
def generate_jwt(method, request_path, api_key, api_secret):
    hostname = "api.coinbase.com"; uri = f"{method} {hostname}{request_path}"
    payload = {'sub': api_key, 'iss': 'cdp', 'nbf': int(time.time()), 'exp': int(time.time()) + 120, 'uri': uri}
    headers = {'kid': api_key, 'nonce': str(uuid.uuid4())}
    return jwt.encode(payload, api_secret, algorithm='ES256', headers=headers)

def make_coinbase_request(product_id, start_ts, end_ts, granularity):
    api_url = "https://api.coinbase.com"; request_path = f"/api/v3/brokerage/products/{product_id}/candles"; full_url = f"{api_url}{request_path}"
    params = {'start': str(start_ts), 'end': str(end_ts), 'granularity': granularity}
    
    # UPDATED: Pass the credentials to the JWT function
    jwt_token = generate_jwt("GET", request_path, COINBASE_API_KEY, COINBASE_API_SECRET)
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {jwt_token}"}
    
    time.sleep(0.5)
    try:
        response = requests.get(full_url, headers=headers, params=params); response.raise_for_status(); return response.json()['candles']
    except Exception as e:
        print(f"API Error: {e}"); return []

def fetch_historical_data_in_chunks(product_id, start_date, end_date, granularity='ONE_MINUTE'):
    all_candles = []; current_start = start_date
    while current_start < end_date:
        chunk_end = min(current_start + timedelta(hours=4), end_date)
        start_ts = int(current_start.timestamp()); end_ts = int(chunk_end.timestamp())
        print(f"Fetching Coinbase data from {current_start} to {chunk_end}...")
        candles = make_coinbase_request(product_id, start_ts, end_ts, granularity)
        if candles: all_candles.extend(candles)
        else: print(f"Warning: No Coinbase data returned for chunk starting at {current_start}")
        current_start += timedelta(hours=4)
    df = pd.DataFrame(all_candles, columns=['start', 'low', 'high', 'open', 'close', 'volume'])
    if not df.empty:
        df['start'] = pd.to_datetime(df['start'], unit='s'); df[['open', 'high', 'low', 'close']] = df[['open', 'high', 'low', 'close']].astype(float); df.set_index('start', inplace=True)
    return df

def calculate_dca_baseline(historical_data, total_investment, start_date, end_date):
    print("\nCalculating Simple Weekly DCA Baseline...")
    dca_dates = pd.date_range(start=start_date, end=end_date, freq='W-MON');
    if not len(dca_dates): return 0, 0
    weekly_investment = total_investment / len(dca_dates); total_btc_bought = 0
    for date in dca_dates:
        try:
            day_data = historical_data.loc[date.strftime('%Y-%m-%d')]; buy_price = day_data.iloc[0]['open']; btc_bought = weekly_investment / buy_price; total_btc_bought += btc_bought
        except (KeyError, IndexError):
            print(f"  - No price data for DCA on {date.date()}, skipping.")
    return total_btc_bought, total_investment

def run_backtest():
    start_date = datetime.strptime(START_DATE_STR, "%Y-%m-%d")
    end_date = datetime.strptime(END_DATE_STR, "%Y-%m-%d")

    print("Initializing Vertex AI client...")
    vertex_client = genai.Client(vertexai=True, project=GCP_PROJECT, location=GCP_LOCATION)

    historical_data = fetch_historical_data_in_chunks(PRODUCT_ID, start_date, end_date)
    if historical_data.empty: print("Fatal Error: Could not fetch any historical data from Coinbase. Aborting."); return

    print("\n--- Running AI Mastermind Backtest ---")
    ai_trades = []
    for day in pd.date_range(start=start_date, end=end_date, freq='D'):
        date_str = day.strftime('%Y-%m-%d')
        recommendation = get_gemini_recommendation(vertex_client, date_str)
        regime, hour = recommendation['regime'], recommendation['hour']
        buy_amount = determine_buy_amount(regime)
        if buy_amount == 0: print(f"  -> Skipping buy for {date_str}."); continue
        try:
            trade_time = day.replace(hour=hour)
            price_row = historical_data.iloc[historical_data.index.get_loc(trade_time, method='nearest')]
            buy_price = price_row['open']
            btc_bought = buy_amount / buy_price
            ai_trades.append({'date': trade_time, 'amount': buy_amount, 'price': buy_price, 'btc': btc_bought})
            print(f"  -> Trade for {date_str}: Buy ${buy_amount:.2f} at {hour}:00 UTC, Price=${buy_price:,.2f}")
        except KeyError:
            print(f"  - No price data for {date_str} at {hour}:00 UTC. Skipping trade.")

    if not ai_trades: print("\nAI strategy made no trades."); return

    total_deployed_ai = sum(trade['amount'] for trade in ai_trades)
    total_btc_bought_ai = sum(trade['btc'] for trade in ai_trades)
    dca_btc, dca_deployed = calculate_dca_baseline(historical_data, total_deployed_ai, start_date, end_date)
    avg_price_ai = total_deployed_ai / total_btc_bought_ai if total_btc_bought_ai else 0
    avg_price_dca = dca_deployed / dca_btc if dca_btc else 0

    print("\n\n--- Backtest Performance Summary ---")
    print(f"Period: {START_DATE_STR} to {END_DATE_STR}")
    print("-" * 80)
    print(f"{'Strategy':<20} | {'Total Deployed':>15} | {'Total BTC Acquired':>20} | {'Average Buy Price':>15}")
    print("-" * 80)
    print(f"🤖 AI Mastermind      | ${total_deployed_ai:>14,.2f} | {total_btc_bought_ai:>20.8f} | ${avg_price_ai:>14,.2f}")
    print(f"🗓️ Simple Weekly DCA  | ${dca_deployed:>14,.2f} | {dca_btc:>20.8f} | ${avg_price_dca:>14,.2f}")
    print("-" * 80)
    
    if dca_btc > 0:
        performance_diff = ((total_btc_bought_ai / dca_btc) - 1) * 100
        print(f"\nConclusion: AI Mastermind acquired {performance_diff:.2f}% {'more' if performance_diff > 0 else 'less'} BTC than Simple DCA.")

if __name__ == "__main__":
    if not COINBASE_API_KEY or not COINBASE_API_SECRET or not GCP_PROJECT or not GCP_LOCATION:
        raise ValueError("Error: COINBASE_API_KEY, COINBASE_API_SECRET, GCP_PROJECT, and GCP_LOCATION environment variables must be set.")
    run_backtest()