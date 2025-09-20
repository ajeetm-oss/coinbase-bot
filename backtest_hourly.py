import os
import pandas as pd
import requests
import time
import jwt
import uuid
from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading

# --- CONFIGURATION ---
PRODUCT_ID = "BTC-USDC"
START_DATE_STR = "2024-05-01"
END_DATE_STR = "2025-05-01"
DAILY_BUDGET = 2400.00
DATA_CACHE_DIR = "data_cache" # Directory to store daily data files

# --- GCP & COINBASE CONFIG ---
API_KEY = os.environ.get("COINBASE_API_KEY")
API_SECRET = os.environ.get("COINBASE_API_SECRET")
API_RATE_LIMITER = threading.Semaphore(10)

# --- Coinbase API Functions ---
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
            else: print(f"API Error for params {params}: {e}")
            return []

def fetch_intraday_data_with_cache(product_id, date):
    """
    Fetches 1-minute data for a single day, using a local cache to speed up runs.
    """
    # Check for cache directory
    if not os.path.exists(DATA_CACHE_DIR):
        os.makedirs(DATA_CACHE_DIR)
        
    filename = os.path.join(DATA_CACHE_DIR, f"{product_id}_{date.strftime('%Y-%m-%d')}.parquet")
    
    if os.path.exists(filename):
        return pd.read_parquet(filename)

    # FIX: Removed the redundant .date() call from the print statement below
    print(f"Fetching 1-minute data for {date}...")
    all_candles = []
    param_chunks = []
    start_of_day = datetime.combine(date, datetime.min.time())
    
    for i in range(6): # 6 chunks of 4 hours = 24 hours
        chunk_start = start_of_day + timedelta(hours=i * 4)
        chunk_end = chunk_start + timedelta(hours=4)
        param_chunks.append({
            'start': int(chunk_start.timestamp()),
            'end': int(chunk_end.timestamp()),
            'granularity': 'ONE_MINUTE'
        })

    with ThreadPoolExecutor(max_workers=6) as executor:
        request_path = f'/api/v3/brokerage/products/{product_id}/candles'
        futures = [executor.submit(make_coinbase_request, request_path, params) for params in param_chunks]
        for future in as_completed(futures):
            if candles := future.result():
                all_candles.extend(candles)

    if not all_candles: return pd.DataFrame()

    df = pd.DataFrame(all_candles, columns=['start', 'low', 'high', 'open', 'close', 'volume'])
    df['start'] = pd.to_datetime(pd.to_numeric(df['start']), unit='s')
    for col in ['low', 'high', 'open', 'close', 'volume']:
        df[col] = pd.to_numeric(df[col])
    df.sort_values(by='start', inplace=True)
    df.set_index('start', inplace=True)
    df = df[~df.index.duplicated(keep='first')]
    
    df.to_parquet(filename) # Save to cache
    return df

# --- MAIN BACKTEST ---
def run_yearly_backtest():
    if not API_KEY or not API_SECRET:
        print("❌ ERROR: Coinbase credentials must be set."); return

    start_date = datetime.strptime(START_DATE_STR, "%Y-%m-%d").date()
    end_date = datetime.strptime(END_DATE_STR, "%Y-%m-%d").date()

    all_hourly_trades = []
    all_lump_sum_trades = []

    print(f"--- Running 1-Year Backtest from {start_date} to {end_date} ---")

    for day in pd.to_datetime(pd.date_range(start=start_date, end=end_date)):
        intraday_data = fetch_intraday_data_with_cache(PRODUCT_ID, day.date())
        if intraday_data.empty or len(intraday_data) < 240: # Skip days with incomplete data
            print(f"Skipping {day.date()} due to insufficient data.")
            continue

        # --- Strategy 1: Hourly DCA ---
        hourly_amount = DAILY_BUDGET / 24.0
        for hour in range(24):
            trade_time = datetime.combine(day.date(), datetime.min.time()).replace(hour=hour)
            try:
                nearest_index = intraday_data.index.get_indexer([trade_time], method='nearest')[0]
                price = intraday_data.iloc[nearest_index]['open']
                all_hourly_trades.append({'amount': hourly_amount, 'price': price})
            except Exception: pass
        
        # --- Strategy 2: Lump Sum at Open ---
        try:
            price = intraday_data.iloc[0]['open']
            all_lump_sum_trades.append({'amount': DAILY_BUDGET, 'price': price})
        except Exception: pass

    # --- Final Performance Analysis ---
    hourly_spent = sum(t['amount'] for t in all_hourly_trades)
    hourly_crypto = sum(t['amount'] / t['price'] for t in all_hourly_trades)
    hourly_avg_price = hourly_spent / hourly_crypto if hourly_crypto else 0

    lump_sum_spent = sum(t['amount'] for t in all_lump_sum_trades)
    lump_sum_crypto = sum(t['amount'] / t['price'] for t in all_lump_sum_trades)
    lump_sum_avg_price = lump_sum_spent / lump_sum_crypto if lump_sum_crypto else 0

    print("\n\n--- 1-Year Backtest Performance Summary ---")
    print(f"Period: {START_DATE_STR} to {END_DATE_STR}")
    print("-" * 80)
    print(f"{'Strategy':<25} | {'Total Deployed':>15} | {'Total Crypto Acquired':>22} | {'Average Buy Price':>15}")
    print("-" * 80)
    print(f"🤖 Hourly DCA            | ${hourly_spent:>14,.2f} | {hourly_crypto:>22.8f} | ${hourly_avg_price:>14,.2f}")
    print(f"🗓️ Lump Sum at Open      | ${lump_sum_spent:>14,.2f} | {lump_sum_crypto:>22.8f} | ${lump_sum_avg_price:>14,.2f}")
    print("-" * 80)

    if lump_sum_avg_price > 0:
        improvement = (hourly_avg_price - lump_sum_avg_price) / lump_sum_avg_price * -100
        print(f"\nConclusion: Over one year, the Hourly DCA strategy's average price was {abs(improvement):.2f}% {'LOWER' if improvement > 0 else 'HIGHER'} than the Lump Sum strategy.")

if __name__ == "__main__":
    run_yearly_backtest()