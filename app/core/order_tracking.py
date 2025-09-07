import re
from dataclasses import dataclass
from typing import Any, Dict, Optional
import logging
import time
from app.utils.order_utils import extract_order_id 

log = logging.getLogger("order-tracking")

#guardrail: regex check for order IDs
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
        start = time.perf_counter()
        session_id = session.get("id")

        # agent.start
        log.info(
            "order tracking start",
            extra={"event": "agent.start", "session_id": session_id, "agent": "OrderTrackingAgent"},
        )

        # fetch order ID from utils
        order_id, err = extract_order_id(message, session)
        if err:
            log.info(
                "order id missing/invalid",
                extra={
                    "event": "guardrail.reject",
                    "session_id": session_id,
                    "agent": "OrderTrackingAgent",
                    "reason": err,
                },
            )
            return TrackResult(response=err)

        # tool.call
        log.info(
            "calling orders api",
            extra={
                "event": "tool.call",
                "session_id": session_id,
                "agent": "OrderTrackingAgent",
                "tool": "OrderTrackingAPI",
                "order_id": order_id,
            },
        )

        # fetch status from mock API with error handling
        try:
            status = self.orders_api.get_status(order_id)
        except Exception:
            log.error(
                "orders api exception",
                extra={
                    "event": "agent.error",
                    "session_id": session_id,
                    "agent": "OrderTrackingAgent",
                    "tool": "OrderTrackingAPI",
                    "order_id": order_id,
                },
                exc_info=True,
            )
            return TrackResult(
                response="I couldn’t fetch the order status right now. Please try again in a moment.",
                tool_calls=[{"tool": "OrderTrackingAPI", "input": {"orderId": order_id}, "result": "error"}],
            )

        log.info(
            "orders api result",
            extra={
                "event": "tool.result",
                "session_id": session_id,
                "agent": "OrderTrackingAgent",
                "tool": "OrderTrackingAPI",
                "order_id": order_id,
                "status": status.get("status"),
                "eta": status.get("eta"),
            },
        )

        tool_call = {
            "tool": "OrderTrackingAPI",
            "input": {"orderId": order_id},
            "result": status,
        }
        human = (
            f"Status for {order_id}: {status.get('status','unknown')}."
            + (f" ETA: {status['eta']}." if status.get('eta') else "")
        )

        # agent.end
        elapsed_ms = int((time.perf_counter() - start) * 1000)
        log.info(
            "order tracking end",
            extra={
                "event": "agent.end",
                "session_id": session_id,
                "agent": "OrderTrackingAgent",
                "ms": elapsed_ms,
            },
        )

        return TrackResult(response=human, tool_calls=[tool_call])
