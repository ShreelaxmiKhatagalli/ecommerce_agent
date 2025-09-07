from typing import Optional, Dict, Any, Tuple
import os, yaml
from app.llm import get_provider
from app.llm.base import LLMMessage
from app.utils.logging import init_logging, get_logger

init_logging()  
log = get_logger(__name__)

def load_config():
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
    path = os.path.join(repo_root, "config.yaml")
    with open(path, "r") as f:
        return yaml.safe_load(f)

config = load_config()

_SYSTEM_PROMPT = (
    "You rewrite short knowledge-base excerpts into a helpful reply for a customer.\n"
    "\n"
    "Rules:\n"
    "1) Output plain natural language only — no Markdown headings, no section titles, no code fences.\n"
    "2) Remove any leading title lines (e.g., lines starting with '# ').\n"
    "3) Prefer concise prose (1–3 sentences). Avoid bullet lists unless absolutely necessary for clarity.\n"
    "4) Keep all facts, numbers, and policies EXACTLY the same. Do not add new claims or disclaimers.\n"
    "5) Do not mention documents, sections, or 'related sections'.\n"
    "6) Return only the rewritten text, with no extra commentary or metadata."
)

_MAX_CHARS = 1200


def _truncate(s: str, limit: int = _MAX_CHARS) -> str:
    return s if len(s) <= limit else s[:limit].rstrip() + "…"


def rephrase_text(text: str, *, logger=None) -> Tuple[str, Optional[Dict[str, Any]]]:
    """
    Rephrase `text` using OllamaProvider (via get_provider()).
    Returns (final_text, tool_call_dict_or_None).

    - If anything fails, returns the original text and None.
    - Always returns a string since provider.generate() guarantees one.
    """
    if not text.strip():
        return text, None

    try:
        llm = get_provider(config)
        messages = [
            LLMMessage(role="system", content=_SYSTEM_PROMPT),
            LLMMessage(
                role="user",
                content=f"Please rephrase the following Markdown:\n\n```md\n{text}\n```"
            ),
        ]
        out = llm.generate(messages)
        out = _truncate(out.strip())

        tool_call = {
            "tool": "LLM.Rephrase",
            "input": {"text": _truncate(text, 200)},
            "result": _truncate(out, 200),
        }

        if logger:
            logger.info("rephrase ok", extra={"event": "llm.rephrase.ok"})
        return out, tool_call

    except Exception:
        if logger:
            logger.error("rephrase failed; using original", exc_info=True)
        return _truncate(text), None
