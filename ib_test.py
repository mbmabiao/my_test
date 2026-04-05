from ib_insync import *

def test_ib_connection():
    ib = IB()
    try:
        ib.connect('127.0.0.1', 7497, clientId=1)
        print("✅ Connected to IBKR API socket")

        account = ib.managedAccounts()[0]
        print(f"📊 Connected to account: {account}")
        return ib
    except Exception as e:
        print(f"❌ Connection failed: {e}")
        return None

if __name__ == "__main__":
    ib = test_ib_connection()

    if ib:
        try:
            # Define stock
            contract = Stock('YINN', 'ARCA', 'USD')

            # Request live (1) or delayed (3) data
            ib.reqMarketDataType(3)  
            ticker = ib.reqMktData(contract)

            # Wait until ticker has data
            ib.sleep(2)  
            print(f"📈 AAPL Price: {ticker.marketPrice():.2f}")
            print(f"📊 Bid: {ticker.bid} | Ask: {ticker.ask}")

        except Exception as e:
            print(f"❌ Market data request failed: {e}")
        finally:
            ib.disconnect()
            print("🔌 Disconnected from IBKR")