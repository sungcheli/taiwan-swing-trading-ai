import requests
from config import FINMIND_TOKEN

TOKEN = FINMIND_TOKEN

print("Testing token against price endpoint...")
r = requests.get(
    "https://api.finmindtrade.com/api/v4/data",
    params={
        "dataset":    "TaiwanStockPrice",
        "data_id":    "2330",
        "start_date": "2024-01-01",
        "end_date":   "2024-01-31",
        "token":      TOKEN,
    }
)
data = r.json()
print(f"Status code : {r.status_code}")
print(f"API status  : {data.get('status')}")
print(f"Message     : {data.get('msg', 'none')}")
if data.get("data"):
    print(f"Rows returned: {len(data['data'])}")
    print(f"First row    : {data['data'][0]}")
else:
    print("No data returned")