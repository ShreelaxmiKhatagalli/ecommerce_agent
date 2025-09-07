from datetime import date, datetime, timedelta, timezone
from typing import Dict

class MockOrdersAPI:
    """
    Single mock API used by both:
      - OrderTrackingHandler.get_status(order_id)
      - OrderCancellationHandler.cancel_order(order_id)

    Fields per order:
      status: one of ["new", "processing", "shipped", "out_for_delivery", "delivered", "cancelled"]
      eta:    ISO date string or None
      created_at: datetime (UTC) when the order was placed
      refunded: bool (True once cancelled successfully)
    """
    def __init__(self):
        now = datetime.now(timezone.utc)
        today = now.date()   

        # --- mock orders with different states ---

        self._db: Dict[str, Dict] = {
            "ORD-1234": {
                "status": "processing",
                "eta": str(today + timedelta(days=3)),
                "created_at": now - timedelta(hours=2),
                "refunded": False,
            },
            "ORD-4567": {
                "status": "processing",
                "eta": str(today + timedelta(days=2)),
                "created_at": now - timedelta(hours=20),
                "refunded": False,
            },
            "ORD-7890": {
                "status": "out_for_delivery",
                "eta": str(today + timedelta(days=1)),
                "created_at": now - timedelta(hours=15),
                "refunded": False,
            },
            "ORD-9999": {
                "status": "delivered",
                "eta": str(today - timedelta(days=1)),
                "created_at": now - timedelta(hours=50),
                "refunded": False,
            },
            "ORD-5555": {
                "status": "cancelled",
                "eta": None,
                "created_at": now - timedelta(hours=3),
                "refunded": True,
            },
            "ORD-1111": {
                "status": "new",
                "eta": str(today + timedelta(days=4)),
                "created_at": now - timedelta(hours=1),
                "refunded": False,
            },
            "ORD-2222": {
                "status": "processing",
                "eta": str(today + timedelta(days=5)),
                "created_at": now - timedelta(hours=26), 
                "refunded": False,
            },
            "ORD-3333": {
                "status": "new",
                "eta": str(today + timedelta(days=2)),
                "created_at": now - timedelta(hours=23),
                "refunded": False,
            },
            "ORD-4444": {
                "status": "processing",
                "eta": str(today + timedelta(days=6)),
                "created_at": now - timedelta(hours=3),
                "refunded": False,
            },
            "ORD-8888": {
                "status": "shipped",
                "eta": str(today + timedelta(days=1)),
                "created_at": now - timedelta(hours=5),
                "refunded": False,
            },
        }

    # ---------- Tracking ----------
    def get_status(self, order_id: str) -> Dict:
        return self._db.get(order_id, {"status": "not_found", "eta": None})

    # ---------- Cancellation ----------
    def cancel_order(self, order_id: str) -> Dict:
        order = self._db.get(order_id)

        # Not found: consistent failure schema
        if not order:
            return {
                "Eligibility": False,
                "reason": "NOT_FOUND",
                "status": "not_found",
                "refunded": False,
            }

        # Idempotent: already cancelled (treat as success)
        if order["status"] == "cancelled":
            return {
                "Eligibility": True,
                "reason": "ALREADY_CANCELLED",
                "status": "cancelled",
                "refunded": True,
            }

        # Cannot cancel shipped or later
        if order["status"] in {"shipped", "out_for_delivery", "delivered"}:
            return {
                "Eligibility": False,
                "reason": "SHIPPED_OR_LATER",
                "status": order["status"],
                "refunded": False,
            }

        # Cannot cancel if older than 24h
        created_at = order.get("created_at")
        if created_at and datetime.now(timezone.utc) - created_at > timedelta(hours=24):
            return {
                "Eligibility": False,
                "reason": "PAST_24H",
                "status": order["status"],
                "refunded": False,
            }

        # Happy path: cancel + refund, and clear ETA
        order["status"] = "cancelled"
        order["refunded"] = True
        order["eta"] = None

        return {
            "Eligibility": True,
            "status": "cancelled",
            "refunded": True,
        }
