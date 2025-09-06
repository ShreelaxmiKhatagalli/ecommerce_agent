import logging
from dataclasses import dataclass
from typing import Dict, Optional

from app.utils.order_utils import extract_order_id

log = logging.getLogger("order-cancellation")

@dataclass
class CancelResult:
    response: str
    agent: str = "OrderCancellationAgent"
    handover: Optional[str] = "OrchestratorAgent → OrderCancellationAgent"
    tool_calls: Optional[list] = None  # [{tool, input, result}]

class OrderCancellationHandler:
    def __init__(self, orders_api):
        self.orders_api = orders_api

    def handle(self, message: str, session: Dict) -> CancelResult:
        order_id, err = extract_order_id(message, session)
        if err:
            return CancelResult(response=err)

        # Call the mock API (it enforces all business rules)
        result = self.orders_api.cancel_order(order_id)
        log.info(f"OrderCancellationAPI called for {order_id} → {result}")

        tool_call = {
            "tool": "OrderCancellationAPI",
            "input": {"orderId": order_id},
            "result": result,
        }

        if not result.get("ok"):
            reason = result.get("reason")
            if reason == "PAST_24H":
                msg = f"Sorry, {order_id} was placed more than 24 hours ago and can’t be cancelled."
            elif reason == "SHIPPED_OR_LATER":
                msg = f"{order_id} has already been {result.get('status')}, so it can’t be cancelled."
            elif reason == "NOT_FOUND":
                msg = f"I couldn’t find {order_id}. Can you double-check the ID?"
            else:
                msg = f"Couldn’t cancel {order_id}. Reason: {reason or 'unknown'}."
            return CancelResult(response=msg, tool_calls=[tool_call])

        # Happy path
        if result.get("reason") == "ALREADY_CANCELLED":
            msg = f"{order_id} is already cancelled."
        else:
            status = result.get("status")
            refunded = result.get("refunded")
            msg = f"Done! {order_id} is now {status}. Refund processed: {bool(refunded)}."
        return CancelResult(response=msg, tool_calls=[tool_call])
