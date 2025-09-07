from dataclasses import dataclass
from typing import Any, Dict, Optional, List
import time

from app.rag.service import RAGService
from app.utils.rephrase import rephrase_text
from app.utils.logging import get_logger

log = get_logger(__name__)

@dataclass
class AgentResult:
    response: str
    agent: str
    tool_calls: list
    handover: Optional[str] = None
    context: Optional[Dict[str, Any]] = None


class InformationAgentRAG:
    def __init__(self, source_path: str | None = None):
        self.rag = RAGService(source_path)

    def handle(self, text: str, session: dict) -> AgentResult:
        start = time.perf_counter()
        tool_calls = []
        session_id = session.get("id")

        # agent.start
        query_summary = (text or "")[:80].replace("\n", " ")
        log.info(
            "information agent start",
            extra={
                "event": "agent.start",
                "session_id": session_id,
                "agent": "InformationAgentRAG",
                "query_summary": query_summary,
            },
        )

        # fetch relevant chunks for given text with error handling
        try:
            hits = self.rag.query(text, k=3)
        except Exception:
            log.error(
                "rag query exception",
                extra={
                    "event": "agent.error",
                    "session_id": session_id,
                    "agent": "InformationAgentRAG",
                },
                exc_info=True,
            )
            return AgentResult(
                response="I couldn’t look that up just now. Please try again in a moment.",
                agent="InformationAgentRAG",
                tool_calls=[{"tool": "RAGService", "input": {"query": "[omitted]"}, "result": "error"}],
                handover="Orchestrator → InformationAgentRAG",
            )

        # log retrieval summary
        log.info(
            "rag retrieve summary",
            extra={
                "event": "rag.retrieve",
                "session_id": session_id,
                "agent": "InformationAgentRAG",
                "k": 3,
                "hit_count": len(hits or []),
                "top_score": (float(hits[0]["score"]) if hits else None),
                "top_title": (hits[0].get("title") if hits else None),
            },
        )

        # guardrail: no hits
        if not hits:
            log.info(
                "no hits fallback",
                extra={
                    "event": "rag.fallback",
                    "session_id": session_id,
                    "agent": "InformationAgentRAG",
                    "reason": "no_hits",
                },
            )
            return AgentResult(
                response="I couldn’t find anything relevant. Could you rephrase?",
                agent="InformationAgentRAG",
                tool_calls=[{"tool": "RAGService", "input": {"query": text}, "result": []}],
                handover="Orchestrator → InformationAgentRAG",
            )

        best = hits[0]["chunk"]
        response = best
        if len(hits) > 1:
            response += "\n\nRelated sections:\n" + "\n".join(
                f"- [{h['rank']}] # {h.get('title') or h['chunk'].splitlines()[0][:100]}…"
                for h in hits[1:]
            )

        # guardrail: cap very long responses (don’t spam output)
        MAX_OUT = 1200
        if len(response) > MAX_OUT:
            response = response[:MAX_OUT].rstrip() + "…"

        tool_payload: List[Dict[str, Any]] = []
        for h in hits:
            tool_payload.append({
                "rank": h.get("rank"),
                "score": h.get("score"),
                "title": h.get("title"),
                "source": h.get("source"),
                "chunk": h.get("chunk"),
            })

        # agent.end
        elapsed_ms = int((time.perf_counter() - start) * 1000)
        log.info(
            "information agent end",
            extra={
                "event": "agent.end",
                "session_id": session_id,
                "agent": "InformationAgentRAG",
                "ms": elapsed_ms,
            },
        )

        tool_calls.append({
                "tool": "RAGService",
                "input": {"query": text},
                "result": tool_payload,
            })

        final_response, rephrase_tool = rephrase_text(response, logger=log)
        if rephrase_tool:
            tool_calls.append(rephrase_tool)

        return AgentResult(
            response=final_response,
            agent="InformationAgentRAG",
            tool_calls=tool_calls,
            handover="Orchestrator → InformationAgentRAG",
            context={"last_info_q": text},
        )
