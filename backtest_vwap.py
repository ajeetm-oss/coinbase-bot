import os
import json
import pandas as pd
import requests
import time
import jwt
import uuid
from datetime import datetime, timedelta
from google import genai
from google.genai import types
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading

# --- CONFIGURATION ---
PRODUCT_ID = "BTC-USDC"
WEEK_START_DATE_STR = "2025-04-06"
WEEKLY_BUDGET = 700.00

# --- STRATEGY & TUNING PARAMETERS ---
EXECUTION_START_HOUR_UTC = 14
EXECUTION_END_HOUR_UTC = 21
NUM_CHILD_ORDERS = 10

# --- GCP & COINBASE CONFIG ---
GCP_PROJECT = os.environ.get('GCP_PROJECT')
LOCATION = "us-central1"
API_KEY = os.environ.get("COINBASE_API_KEY")
API_SECRET = os.environ.get("COINBASE_API_SECRET")

# --- Initialize Gemini & Rate Limiter ---
client = genai.Client(vertexai=True, project=GCP_PROJECT, location=LOCATION)
model_name = "gemini-2.5-pro"
API_RATE_LIMITER = threading.Semaphore(10)

def generate_jwt(method, request_path):
    hostname = "api.coinbase.com"; uri = f"{method} {hostname}{request_path}"
    payload = {'sub': API_KEY, 'iss': 'cdp', 'nbf': int(time.time()), 'exp': int(time.time()) + 120, 'uri': uri}
    return jwt.encode(payload, API_SECRET, algorithm='ES256', headers={'kid': API_KEY, 'nonce': str(uuid.uuid4())})

def make_coinbase_request(request_path, params):
    with API_RATE_LIMITER:
        url = f"https://api.coinbase.com{request_path}"
        token = generate_jwt("GET", request_path)
        headers = {'Authorization': f'Bearer {token}'}
        try:
            time.sleep(0.1)
            response = requests.get(url, headers=headers, params=params, timeout=30)
            response.raise_for_status()
            return response.json().get('candles', [])
        except Exception as e:
            if '429' in str(e): print("Rate limit hit, sleeping..."); time.sleep(5)
            else: print(f"API Error: {e}")
            return []

def fetch_historical_data(product_id, start_date, end_date, granularity):
    """
    MODIFIED: Corrected the API call to include the 'granularity' parameter,
    which was causing a 400 Bad Request error.
    """
    filename = f"{product_id}_{granularity}_{start_date.date()}_{end_date.date()}.parquet"
    if os.path.exists(filename):
        print(f"Loading cached {granularity} data from {filename}...")
        return pd.read_parquet(filename)
    
    print(f"Fetching Coinbase {granularity} data from {start_date.date()} to {end_date.date()} in parallel...")
    all_candles = []
    
    # Create a list of all parameter dictionaries for each chunk
    param_chunks = []
    current_start = start_date
    delta = timedelta(days=200) if granularity == 'ONE_DAY' else timedelta(hours=4)
    while current_start < end_date:
        chunk_end = min(current_start + delta, end_date)
        # FIX: The 'granularity' key was missing here. It has been added.
        param_chunks.append({
            'start': int(current_start.timestamp()),
            'end': int(chunk_end.timestamp()),
            'granularity': granularity
        })
        current_start += delta
        
    with ThreadPoolExecutor(max_workers=20) as executor:
        request_path = f'/api/v3/brokerage/products/{product_id}/candles'
        futures = [executor.submit(make_coinbase_request, request_path, params) for params in param_chunks]
        for future in as_completed(futures):
            if candles := future.result():
                all_candles.extend(candles)

    if not all_candles: return pd.DataFrame()

    df = pd.DataFrame(all_candles, columns=['start', 'low', 'high', 'open', 'close', 'volume'])
    df['start'] = pd.to_datetime(pd.to_numeric(df['start']), unit='s')
    for col in ['low', 'high', 'open', 'close', 'volume']: df[col] = pd.to_numeric(df[col])
    df.sort_values(by='start', inplace=True); df.set_index('start', inplace=True); df = df[~df.index.duplicated(keep='first')]
    
    try:
        df.to_parquet(filename)
        print(f"Successfully fetched and saved {len(df)} {granularity} candles to {filename}.")
    except Exception as e:
        print(f"Warning: Could not save data to cache file {filename}. Error: {e}")
    return df

def get_weekly_buying_plan(start_date, historical_data_string):
    """Makes one strategic call to Gemini to get a 7-day purchasing plan."""
    print(f"\n--- 🧠 AI Mastermind is creating a strategic plan for the week of {start_date.strftime('%Y-%m-%d')} ---")
    prompt = f"""
    You are a Lead Quantitative Analyst. Your mission is to create a 7-day purchasing plan for Bitcoin ({PRODUCT_ID}) for the week starting {start_date.strftime('%Y-%m-%d')}.

    **Objective:** Achieve the lowest possible average purchase price for the week by strategically allocating capital.

    **Constraints & Tools:**
    1.  **Weekly Budget:** You have ${WEEKLY_BUDGET:,.2f} to allocate.
    2.  **Allocation:** You can allocate the budget across the 7 days. You can buy more on some days, less on others, or skip a day entirely (`"amount_to_buy": 0`).
    3.  **The total of all `amount_to_buy` values must equal the weekly budget.**
    4.  **Use Google Search** to find any news or events this week that could impact the price.

    **Historical Context (Last 30 Days of Daily Candles):**
    ```
    {historical_data_string}
    ```

    **Required Output:**
    Return ONLY a JSON object with a key "weekly_plan" containing a list of exactly 7 daily plan objects. Each object must have "day_of_week", "date", "amount_to_buy", and a concise "rationale".
    """
    try:
        # FIX: Re-added the grounding tool to the configuration
        grounding_tool = types.Tool(google_search=types.GoogleSearch())
        config = types.GenerateContentConfig(
            temperature=0.0,
            tools=[grounding_tool] # [cite: 21]
        )
        response = client.models.generate_content(model=f"publishers/google/models/{model_name}", contents=prompt, config=config)
        plan = json.loads(response.text.strip().replace('```json', '').replace('```', '')).get("weekly_plan")
        if not plan or len(plan) != 7: raise Exception("Plan is incomplete or malformed.")
        print("✅ Strategic plan received from AI Mastermind.")
        return plan
    except Exception as e:
        print(f"❌ Could not generate a weekly plan. Error: {e}")
        return None

def execute_intraday_dca(date, daily_budget, intraday_data):
    trades = []
    if daily_budget < 1: return trades
    child_order_size = daily_budget / NUM_CHILD_ORDERS
    execution_window_hours = EXECUTION_END_HOUR_UTC - EXECUTION_START_HOUR_UTC
    interval_minutes = (execution_window_hours * 60) / NUM_CHILD_ORDERS
    print(f"   - Executing Intraday DCA for ${daily_budget:,.2f}: {NUM_CHILD_ORDERS} trades, every {interval_minutes:.0f} mins.")
    for i in range(NUM_CHILD_ORDERS):
        trade_minute = i * interval_minutes
        trade_time = datetime.combine(date, datetime.min.time()).replace(hour=EXECUTION_START_HOUR_UTC) + timedelta(minutes=trade_minute)
        try:
            price_row = intraday_data.iloc[intraday_data.index.get_indexer([trade_time], method='nearest')[0]]
            buy_price = price_row['open']
            trades.append({'amount': child_order_size, 'price': buy_price})
            print(f"     - Child Order {i+1}/{NUM_CHILD_ORDERS}: Bought ${child_order_size:,.2f} at {trade_time.strftime('%H:%M')} UTC, Price=${buy_price:,.2f}")
        except Exception as e:
            print(f"     - Could not execute child order at {trade_time.strftime('%H:%M')}. Error: {e}")
    return trades

def run_intraday_backtest():
    if not all([API_KEY, API_SECRET, GCP_PROJECT, LOCATION]):
        print("❌ ERROR: All required environment variables must be set."); return

    week_start_date = datetime.strptime(WEEK_START_DATE_STR, "%Y-%m-%d").date()
    
    print("--- fetching historical data ---")
    try:
        daily_data_start = datetime.combine(week_start_date - timedelta(days=30), datetime.min.time())
        daily_data_end = datetime.combine(week_start_date, datetime.min.time())
        daily_data = fetch_historical_data(PRODUCT_ID, daily_data_start, daily_data_end, 'ONE_DAY')
        historical_data_string = daily_data[['high', 'low', 'close', 'volume']].to_string(index=False)
        
        intraday_start = datetime.combine(week_start_date, datetime.min.time())
        intraday_end = datetime.combine(week_start_date + timedelta(days=7), datetime.min.time())
        intraday_data = fetch_historical_data(PRODUCT_ID, intraday_start, intraday_end, 'ONE_MINUTE')
    except Exception as e:
        print(f"❌ Fatal Error: Could not fetch historical data. Error: {e}"); return
        
    weekly_plan = get_weekly_buying_plan(week_start_date, historical_data_string)
    if not weekly_plan: return

    print("\n--- 📈 Executing 7-Day Backtest ---")
    ai_trades = []; baseline_trades = []
    for i in range(7):
        current_date = week_start_date + timedelta(days=i)
        date_str = current_date.strftime('%Y-%m-%d')
        daily_plan = weekly_plan[i]; amount_to_buy = daily_plan.get('amount_to_buy', 0)
        print(f"\nProcessing {date_str} (Day {i+1}):")
        print(f"   - AI Plan: Buy ${amount_to_buy:,.2f}. Rationale: {daily_plan.get('rationale')}")
        
        day_intraday_data = intraday_data.loc[date_str]
        executed_ai_trades = execute_intraday_dca(current_date, amount_to_buy, day_intraday_data)
        ai_trades.extend(executed_ai_trades)
        
        baseline_amount = WEEKLY_BUDGET / 7
        print(f"   - Baseline Plan: Buy ${baseline_amount:,.2f} at 00:00 UTC.")
        try:
            baseline_price = day_intraday_data.iloc[0]['open']
            print(f"     ✅ EXECUTED Baseline Buy: ${baseline_amount:,.2f} at 00:00 UTC, Price=${baseline_price:,.2f}")
            baseline_trades.append({'amount': baseline_amount, 'price': baseline_price})
        except Exception as e: print(f"     - Could not execute baseline buy. Error: {e}")

    ai_total_spent = sum(t['amount'] for t in ai_trades); ai_total_crypto = sum(t['amount'] / t['price'] for t in ai_trades)
    ai_avg_price = ai_total_spent / ai_total_crypto if ai_total_crypto else 0
    baseline_total_spent = sum(t['amount'] for t in baseline_trades); baseline_total_crypto = sum(t['amount'] / t['price'] for t in baseline_trades)
    baseline_avg_price = baseline_total_spent / baseline_total_crypto if baseline_total_crypto else 0

    print("\n\n--- Backtest Performance Summary ---")
    print(f"Period: {week_start_date} to {week_start_date + timedelta(days=6)}")
    print("-" * 80)
    print(f"{'Strategy':<25} | {'Total Deployed':>15} | {'Total Crypto Acquired':>22} | {'Average Buy Price':>15}")
    print("-" * 80)
    print(f"🤖 AI VWAP Planner         | ${ai_total_spent:>14,.2f} | {ai_total_crypto:>22.8f} | ${ai_avg_price:>14,.2f}")
    print(f"🗓️ Simple Daily DCA        | ${baseline_total_spent:>14,.2f} | {baseline_total_crypto:>22.8f} | ${baseline_avg_price:>14,.2f}")
    print("-" * 80)
    if baseline_total_crypto > 0:
        improvement = (ai_avg_price - baseline_avg_price) / baseline_avg_price * -100
        print(f"\nConclusion: The AI Mastermind's average buy price was {abs(improvement):.2f}% {'LOWER' if improvement > 0 else 'HIGHER'} than the baseline.")

if __name__ == "__main__":
    run_intraday_backtest()