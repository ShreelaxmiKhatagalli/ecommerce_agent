from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Tuple
import json
from app.llm.base import LLMMessage
from app.core.order_tracking import OrderTrackingHandler
from app.core.order_cancellation import OrderCancellationHandler
from app.core.information import InformationAgentRAG
from app.mock_api.orders_mock import MockOrdersAPI

from app.utils.logging import get_logger
log = get_logger(__name__)

AgentName = Literal["OrderCancellationAgent", "OrderTrackingAgent", "InformationAgentRAG", "OrchestratorAgent"]

INTENTS = ("cancel_order", "track_order", "info", "unknown")

_orders_api = MockOrdersAPI()
_track_handler = OrderTrackingHandler(_orders_api)
_cancel_handler = OrderCancellationHandler(_orders_api)
_info_agent = InformationAgentRAG()

@dataclass
class OrchestratorResult:
    response: str
    agent: AgentName
    handover: Optional[str]
    tool_calls: Optional[List[Dict]] = None

class OrchestratorAgent:
    """
    V1: uses the LLM to classify user intent.
    """
    def __init__(self, llm):
        self.llm = llm

    def _classify_intent(self, text: str) -> Tuple[str, float]:
        """
        Ask the LLM to return STRICT JSON: {"intent": <one of INTENTS>, "confidence": 0-1}
        """
        sys = (
            "You are an intent classifier for an e-commerce assistant.\n"
            "Choose exactly ONE intent from this list:\n"
            f"{INTENTS}\n"
            "Definitions:\n"
            "- cancel_order: user wants to cancel an order.\n"
            "- track_order: user asks about shipping, delivery, status, where the package is.\n"
            "- info: user asks for product info/FAQ/general help not tied to a specific order.\n"
            "- unknown: cannot determine.\n"
            "Output ONLY compact JSON with keys intent and confidence (0..1). No prose."
        )
        user = f'TEXT: """{text}"""'
        messages = [
            LLMMessage(role="system", content=sys),
            LLMMessage(role="user", content=user),
        ]
        raw = self.llm.generate(messages)
        log.info("classifier output", extra={"event": "classifier.output", "payload": raw})

        # error handling
        try:
            data = json.loads(raw)
            intent = data.get("intent", "unknown")
            conf = float(data.get("confidence", 0))
            # guardrail: valid intent
            if intent not in INTENTS:  
                intent, conf = "unknown", 0.0
        except Exception:
            intent, conf = "unknown", 0.0
        return intent, conf

    def route(self, message: str, session: Dict) -> OrchestratorResult:

        session.setdefault("history", []).append({"role": "user", "content": message})
        session.setdefault("context", {})

        intent, _conf = self._classify_intent(message)
        log.info(
            "intent detected",
            extra={
                "event": "intent.detected",
                "session_id": session.get("session_id"),
                "intent": intent,
                "confidence": _conf,
            },
        )
        session["context"]["last_intent"] = intent

        if intent == "cancel_order":
            log.info(
                "routing to agent",
                extra={"event": "route.decision", "session_id": session.get("session_id"), "agent": "OrderCancellationAgent"},
            )
            try:
                cr = _cancel_handler.handle(message, session)
            except Exception:
                log.error(
                    "agent exception",
                    extra={"event": "agent.error", "session_id": session.get("session_id"), "agent": "OrderCancellationAgent"},
                    exc_info=True,
                )
                return OrchestratorResult(
                    response="Something went wrong while using OrderCancellationAgent. Please try again.",
                    agent="OrderCancellationAgent",
                    handover="OrchestratorAgent → OrderCancellationAgent",
                    tool_calls=[],
                )
            log.info(
                "agent finished",
                extra={"event": "agent.end", "session_id": session.get("session_id"), "agent": "OrderCancellationAgent"},
            )
            return OrchestratorResult(
                response=cr.response,
                agent=cr.agent,
                handover=cr.handover,
                tool_calls=cr.tool_calls,
            )
        if intent == "track_order":
            log.info(
                "routing to agent",
                extra={"event": "route.decision", "session_id": session.get("session_id"), "agent": "OrderTrackingAgent"},
            )
            try:
                tr = _track_handler.handle(message, session)
            except Exception:
                log.error(
                    "agent exception",
                    extra={"event": "agent.error", "session_id": session.get("session_id"), "agent": "OrderTrackingAgent"},
                    exc_info=True,
                )
                return OrchestratorResult(
                    response="Something went wrong while using OrderTrackingAgent. Please try again.",
                    agent="OrderTrackingAgent",
                    handover="OrchestratorAgent → OrderTrackingAgent",
                    tool_calls=[],
                )
            log.info(
                "agent finished",
                extra={"event": "agent.end", "session_id": session.get("session_id"), "agent": "OrderTrackingAgent"},
            )
            return OrchestratorResult(
                response=tr.response,
                agent="OrderTrackingAgent",
                handover=tr.handover,
                tool_calls=tr.tool_calls,
            )

        if intent == "info":
            log.info(
                "routing to agent",
                extra={"event": "route.decision", "session_id": session.get("session_id"), "agent": "InformationAgentRAG"},
            )
            try:
                ir = _info_agent.handle(message, session)
            except Exception:
                log.error(
                    "agent exception",
                    extra={"event": "agent.error", "session_id": session.get("session_id"), "agent": "InformationAgentRAG"},
                    exc_info=True,
                )
                return OrchestratorResult(
                    response="Something went wrong while using InformationAgentRAG. Please try again.",
                    agent="InformationAgentRAG",
                    handover="OrchestratorAgent → InformationAgentRAG",
                    tool_calls=[],
                )
            log.info(
                "agent finished",
                extra={"event": "agent.end", "session_id": session.get("session_id"), "agent": "InformationAgentRAG"},
            )
            return OrchestratorResult(
                response=ir.response,
                agent="InformationAgentRAG",
                handover=ir.handover,
                tool_calls=ir.tool_calls,
            )
        
        if intent == "unknown":
            log.info(
                "routing to agent",
                extra={"event": "route.decision", "session_id": session.get("session_id"), "agent": "OrchestratorAgent"},
            )
            return OrchestratorResult(
                response="I didn’t catch that. Could you please repeat your request?",
                agent="OrchestratorAgent",
                handover=None,
            )

        log.info(
            "routing to agent",
            extra={"event": "route.decision", "session_id": session.get("session_id"), "agent": "OrchestratorAgent"},
        )
        return OrchestratorResult(
            response="I can help cancel orders, track orders, or answer FAQs. What do you need?",
            agent="OrchestratorAgent",
        )
