from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Tuple
import json
from app.llm.base import LLMMessage
from app.core.order_tracking import OrderTrackingHandler
from app.core.order_cancellation import OrderCancellationHandler
from app.core.information import InformationAgentRAG
from app.core.orders_mock import MockOrdersAPI

AgentName = Literal["OrderCancellationAgent", "OrderTrackingAgent", "InfoAgent", "OrchestratorAgent"]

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
    tool_calls: Optional[List[Dict]] = None  # reserved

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
        print("Classifier raw output:", raw)
        try:
            data = json.loads(raw)
            intent = data.get("intent", "unknown")
            conf = float(data.get("confidence", 0))
            if intent not in INTENTS:  # guardrail-lite
                intent, conf = "unknown", 0.0
        except Exception:
            intent, conf = "unknown", 0.0
        return intent, conf

    def route(self, message: str, session: Dict) -> OrchestratorResult:
        session.setdefault("history", []).append({"role": "user", "content": message})

        intent, _conf = self._classify_intent(message)

        if intent == "cancel_order":
            cr = _cancel_handler.handle(message, session)
            return OrchestratorResult(
                response=cr.response,
                agent=cr.agent,
                handover=cr.handover,
                tool_calls=cr.tool_calls,
            )
        if intent == "track_order":
            tr = _track_handler.handle(message, session)
            return OrchestratorResult(
                response=tr.response,
                agent="OrderTrackingAgent",
                handover=tr.handover,
                tool_calls=tr.tool_calls,
            )

        if intent == "info":
            ir = _info_agent.handle(message, session)
            return OrchestratorResult(
                response=ir.response,
                agent="InfoAgent",
                handover=ir.handover,
                tool_calls=ir.tool_calls,
            )
        
        if intent == "unknown":
            return OrchestratorResult(
                    response="I didn’t catch that. Could you please repeat your request?",
                    agent="OrchestratorAgent",
                    handover=None,
                )

        return OrchestratorResult(
            response="I can help cancel orders, track orders, or answer FAQs. What do you need?",
            agent="OrchestratorAgent",
        )
