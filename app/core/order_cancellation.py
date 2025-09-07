import logging
from dataclasses import dataclass
from typing import Dict, Optional
import time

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
        start = time.perf_counter()
        session_id = session.get("id")

        # agent.start
        log.info(
            "order cancellation start",
            extra={"event": "agent.start", "session_id": session_id, "agent": "OrderCancellationAgent"},
        )

        # Guardrail: extract order ID (reuse existing util + behavior)
        order_id, err = extract_order_id(message, session)
        if err:
            log.info(
                "order id missing/invalid",
                extra={
                    "event": "guardrail.reject",
                    "session_id": session_id,
                    "agent": "OrderCancellationAgent",
                    "reason": err,
                },
            )
            return CancelResult(response=err)

        current_status = None
        try:
            current_status = self.orders_api.get_status(order_id)
        except Exception:
            pass  
        
        log.info(
            "pre-cancel status check",
            extra={
                "event": "order.pre_status",
                "session_id": session_id,
                "agent": "OrderCancellationAgent",
                "order_id": order_id,
                "status": current_status.get("status") if current_status else None,
                "refunded": current_status.get("refunded") if current_status else None,
            },
        )

        # tool.call
        log.info(
            "calling orders api",
            extra={
                "event": "tool.call",
                "session_id": session_id,
                "agent": "OrderCancellationAgent",
                "tool": "OrderCancellationAPI",
                "order_id": order_id,
            },
        )

        # Call the mock API
        try:
            result = self.orders_api.cancel_order(order_id)
        except Exception:
            log.error(
                "orders api exception",
                extra={
                    "event": "agent.error",
                    "session_id": session_id,
                    "agent": "OrderCancellationAgent",
                    "tool": "OrderCancellationAPI",
                    "order_id": order_id,
                },
                exc_info=True,
            )
            return CancelResult(
                response="I couldn’t cancel the order right now. Please try again in a moment.",
                tool_calls=[{"tool": "OrderCancellationAPI", "input": {"orderId": order_id}, "result": "error"}],
            )
        
        log.info(f"OrderCancellationAPI called for {order_id} → {result}")

        log.info(
            "orders api result",
            extra={
                "event": "tool.result",
                "session_id": session_id,
                "agent": "OrderCancellationAgent",
                "tool": "OrderCancellationAPI",
                "order_id": order_id,
                "status": result.get("status"),
                "reason": result.get("reason"),
                "Eligibility": result.get("Eligibility"),
            },
        )

        tool_call = {
            "tool": "OrderCancellationAPI",
            "input": {"orderId": order_id},
            "result": result,
        }

        if not result.get("Eligibility"):
            reason = result.get("reason")
            if reason == "PAST_24H":
                msg = f"Sorry, {order_id} was placed more than 24 hours ago and can’t be cancelled."
            elif reason == "SHIPPED_OR_LATER":
                msg = f"{order_id} has already been {result.get('status')}, so it can’t be cancelled."
            elif reason == "NOT_FOUND":
                msg = f"I couldn’t find {order_id}. Can you double-check the ID?"
            else:
                msg = f"Couldn’t cancel {order_id}. Reason: {reason or 'unknown'}."
            elapsed_ms = int((time.perf_counter() - start) * 1000)
            log.info(
                "order cancellation end",
                extra={"event": "agent.end", "session_id": session_id, "agent": "OrderCancellationAgent", "ms": elapsed_ms},
            )
            return CancelResult(response=msg, tool_calls=[tool_call])

        if result.get("reason") == "ALREADY_CANCELLED":
            msg = f"{order_id} is already cancelled."
        else:
            status = result.get("status")
            refunded = result.get("refunded")
            msg = f"Done! {order_id} is now {status}. Refund processed: {bool(refunded)}."

        # agent.end
        elapsed_ms = int((time.perf_counter() - start) * 1000)
        log.info(
            "order cancellation end",
            extra={"event": "agent.end", "session_id": session_id, "agent": "OrderCancellationAgent", "ms": elapsed_ms},
        )

        return CancelResult(response=msg, tool_calls=[tool_call])
