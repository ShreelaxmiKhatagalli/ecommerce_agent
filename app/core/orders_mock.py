from datetime import date, timedelta

class MockOrdersAPI:
    _db = {
        "ORD-1234": {"status": "processing", "eta": str(date.today() + timedelta(days=3))},
        "ORD-4567": {"status": "shipped",    "eta": str(date.today() + timedelta(days=2))},
        "ORD-7890": {"status": "out_for_delivery", "eta": str(date.today() + timedelta(days=1))},
        "ORD-9999": {"status": "delivered",  "eta": str(date.today() - timedelta(days=1))},
        "ORD-5555": {"status": "cancelled",  "eta": None},
    }

    def get_status(self, order_id: str):
        return self._db.get(order_id, {"status": "not_found", "eta": None})
