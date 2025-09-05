import re
from dataclasses import dataclass
from typing import Any, Dict, Optional
import logging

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
        #fetch order ID from context
        context = session.setdefault("context", {})

        # try to extract order ID from message
        text = (message or "").strip()        
        ids = ORDER_ID_RE.findall(text)
        # if multiple IDs, ask which one
        if len(ids) > 1:
            uniq = sorted({i.upper() for i in ids})
            return TrackResult(
                response=(
                    "I found multiple order IDs: "
                    + ", ".join(uniq)
                    + ". Which one should I track?"
                )
            )
        
        if len(ids) == 1:
            order_id = ids[0].upper()

        else:
            order_id = context.get("last_order_id")

            # if no order ID in message or in context
            if not order_id:
                if "ord" in text.lower():
                    return TrackResult(
                        response="I couldn’t detect a valid order ID. Please send it like: ORD-1234."
                    )
                return TrackResult(
                    response="Sure—what’s your order ID? It should look like ORD-1234."
                )


        # fetch status from mock API
        status = self.orders_api.get_status(order_id)
        log.info(f"OrderTrackingAPI called for {order_id} → {status}")

        # save last_order_id in context
        context["last_order_id"] = order_id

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
