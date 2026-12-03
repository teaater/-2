import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.tools import Context, call
from shop import service

service.reset()
tests = [
    ("get_order", '{"order_id":"№ 10 458"}', "C-1001"),
    ("get_order", '{"order_id":"10466"}', "C-1001"),
    ("get_stock", '{"sku":"ORN-PRO"}', "C-1003"),
    ("create_return", '{"order_id":"10412","sku":"SIR-R10","reason":"not_suitable","quantity":1}', "C-1003"),
    ("issue_refund", '{"order_id":"10466","amount":"1"}', "C-1002"),
]

for name, arguments, customer_id in tests:
    result = call(name, arguments, Context(customer_id))
    print(name, result.status, result.reason or "", result.content)
