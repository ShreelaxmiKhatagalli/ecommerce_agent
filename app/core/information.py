from dataclasses import dataclass
from typing import Any, Dict, Optional, List
from app.rag.service import RAGService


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
        # fetch relevant chunks for given text
        hits = self.rag.query(text, k=3)
        if not hits:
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
                f"- [{h['rank']}] {h['chunk'].splitlines()[0][:100]}…" for h in hits[1:]
            )

        return AgentResult(
            response=response,
            agent="InformationAgentRAG",
            tool_calls=[{
                "tool": "RAGService",
                "input": {"query": text},
                "result": [{"rank": h["rank"], "score": h["score"]} for h in hits],
            }],
            handover="Orchestrator → InformationAgentRAG",
            context={"last_info_q": text},
        )
