import os
import json
import uuid
from coinbase.rest import RESTClient
from google.cloud import secretmanager, firestore

# --- GCP CLIENTS & CONFIG ---
PROJECT_ID = os.environ.get('GCP_PROJECT')
secret_client = secretmanager.SecretManagerServiceClient()
db = firestore.Client()

def get_secret(secret_id):
    """Fetches a secret from Google Cloud Secret Manager."""
    name = f"projects/{PROJECT_ID}/secrets/{secret_id}/versions/latest"
    return secret_client.access_secret_version(request={"name": name}).payload.data.decode("UTF-8")

def execute_trade(client, product_id, quote_size):
    """Executes a single trade and returns the amount spent if successful."""
    try:
        print(f"--- Placing Order: {quote_size} of {product_id} ---")
        order_response = client.market_order_buy(
            client_order_id=str(uuid.uuid4()),
            product_id=product_id,
            quote_size=str(quote_size)
        )
        order_dict = order_response.to_dict()
        
        if order_dict.get('success'):
            print(f"✅ Success! Order placed for {product_id}.")
            return float(quote_size) # Return the amount spent
        else:
            error_msg = order_dict.get('error_response', {}).get('message', 'Unknown error')
            print(f"❌ Order for {product_id} rejected by Coinbase: {error_msg}")
            return 0.0 # Return 0 if the trade failed

    except Exception as e:
        print(f"❌ SCRIPT ERROR for {product_id}: {e}")
        return 0.0 # Return 0 on script error

def run_daily_buys(request):
    """
    Main entry point: Reads config and trades from Firestore, executes, and updates total spent.
    """
    print("Daily buy process triggered.")
    
    # --- 1. Get State & Config from Firestore ---
    try:
        state_ref = db.collection('bot_state').document('cumulative_spend')
        state = state_ref.get().to_dict()
        total_spent = state.get('total_spent', 0)
        spend_limit = state.get('spend_limit', 0)
        
        print(f"Current spend: ${total_spent:,.2f} / Limit: ${spend_limit:,.2f}")
        
        if total_spent >= spend_limit:
            message = "Spend limit reached. No trades will be executed."
            print(f"🛑 {message}")
            return message, 200
    except Exception as e:
        print(f"Failed to read from Firestore: {e}"); return "Firestore Read Error", 500

    # --- 2. Authenticate with Coinbase ---
    try:
        api_key = get_secret("coinbase-api-key")
        api_secret = get_secret("coinbase-api-secret")
        coinbase_client = RESTClient(api_key=api_key, api_secret=api_secret)
    except Exception as e:
        print(f"Failed to get Coinbase credentials: {e}"); return "Auth Error", 500

    # --- 3. Load Trades from 'daily_trades' Firestore Collection ---
    try:
        trades_query = db.collection('daily_trades').stream()
        trades = [doc.to_dict() for doc in trades_query]
        print(f"Successfully loaded {len(trades)} trade configurations from Firestore.")
    except Exception as e:
        print(f"Failed to load trades from Firestore: {e}"); return "Firestore Read Error", 500

    # --- 4. Execute Trades ---
    total_spent_today = 0.0
    for trade in trades:
        if trade.get('is_active', False):
            amount_spent = execute_trade(coinbase_client, trade['product_id'], trade['purchase_amount'])
            total_spent_today += amount_spent
        else:
            print(f"Skipping inactive trade: {trade['asset_name']}")
    
    # --- 5. Update Total Spent in Firestore ---
    if total_spent_today > 0:
        try:
            state_ref.update({'total_spent': firestore.Increment(total_spent_today)})
            print(f"Successfully updated total spent in Firestore by ${total_spent_today:.2f}.")
        except Exception as e:
            print(f"Failed to update Firestore: {e}"); return "Firestore Write Error", 500

    return "Daily buy process complete.", 200