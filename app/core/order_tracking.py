import re
from dataclasses import dataclass
from typing import Any, Dict, Optional
import logging
from app.utils.order_utils import extract_order_id 

log = logging.getLogger("order-tracking")

ORDER_ID_RE = re.compile(r"\bORD-\d{4}\b", re.IGNORECASE)

@dataclass
class TrackResult:
    response: str
    agent: str = "OrderTrackingAgent"
    handover: Optional[str] = "OrchestratorAgent → OrderTrackingAgent"
    tool_calls: Optional[list] = None  # [{tool, input, result}]

class OrderTrackingHandler:
    def __init__(self, orders_api):
        self.orders_api = orders_api

    def handle(self, message: str, session: Dict) -> TrackResult:
        #fetch order ID from utils
        order_id, err = extract_order_id(message, session)
        if err:
            return TrackResult(response=err)

        # fetch status from mock API
        status = self.orders_api.get_status(order_id)
        log.info(f"OrderTrackingAPI called for {order_id} → {status}")

        tool_call = {
            "tool": "OrderTrackingAPI",
            "input": {"orderId": order_id},
            "result": status,
        }
        human = (
            f"Status for {order_id}: {status.get('status','unknown')}."
            + (f" ETA: {status['eta']}." if status.get('eta') else "")
        )
        return TrackResult(response=human, tool_calls=[tool_call])
