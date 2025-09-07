from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field, constr
from typing import Optional, Dict, Any, List
import os, yaml, re, time, uuid

from app.utils.logging import init_logging, get_logger

from app.llm import get_provider
from app.core.orchestrator import OrchestratorAgent

from app.core.state import RedisStore
from app.llm import get_provider

#---------------- Logging ----------------
init_logging()  
log = get_logger(__name__)

# ------------ Config loader -------------
def load_config():
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
    path = os.path.join(repo_root, "config.yaml")
    log.info("config loaded", extra={"event": "config.load", "path": path})
    with open(path, "r") as f:
        return yaml.safe_load(f)

config = load_config()

# ---------------- Setup ----------------
llm = get_provider(config)

orchestrator = OrchestratorAgent(llm=llm)

app = FastAPI(title="E-commerce Assistant")

memory = RedisStore()

# -------- Request/Response models and input guardrail ---------

class ChatRequest(BaseModel):
    session_id: str
    message: str

class ChatResponse(BaseModel):
    response: str
    agent: str
    tool_calls: Optional[List[Dict[str, Any]]] = None
    handover: Optional[str] = None

class SessionState(BaseModel):
    session_id: str
    history: List[Dict[str, Any]]

# ---------------- Input normalization guardrail ----------------
_CONTROL_CHARS = "".join(map(chr, list(range(0, 32)) + [127]))
_CONTROL_TABLE = str.maketrans({c: " " for c in _CONTROL_CHARS})
_WHITESPACE_RE = re.compile(r"\s+")

def normalize_text(s: str, max_len: int = 2000) -> str:
    cleaned = s.translate(_CONTROL_TABLE)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    if len(cleaned) > max_len:
        cleaned = cleaned[:max_len].rstrip()
    return cleaned

# ---------------- Request ID middleware (logging) ----------------
@app.middleware("http")
async def request_context(request: Request, call_next):
    req_id = uuid.uuid4().hex
    request.state.request_id = req_id
    start = time.perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    except Exception:
        log.error("unhandled exception",
            extra={"event": "error", "request_id": req_id, "path": request.url.path, "method": request.method},
            exc_info=True,
        )
        raise
    finally:
        latency_ms = int((time.perf_counter() - start) * 1000)
        session_id = getattr(request.state, "session_id", None)
        log.info("request completed",
            extra={
                "event": "request.out",
                "request_id": req_id,
                "session_id": session_id,
                "path": request.url.path,
                "method": request.method,
                "status": status,
                "latency_ms": latency_ms,
            },
        )
# ---------------- Health & session inspection ----------------
@app.get("/health")
def health():
    return {"ok": True}

@app.get("/session/{session_id}", response_model=SessionState)
def get_session(session_id: str):
    session = memory.get(session_id)
    session.setdefault("history", [])
    session.setdefault("context", {})  
    return SessionState(session_id=session_id, history=session.get("history", []))

# ---------------- Main chat endpoint (guardrails + logging) ----------------
@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest, request: Request):
    # Make session_id visible to middleware log
    request.state.session_id = req.session_id
    req_id = request.state.request_id
    # Normalize input
    normalized_text = normalize_text(req.message)
    if not normalized_text:
        log.info(
            "empty after normalization",
            extra={
                "event": "guardrail.reject",
                "request_id": req_id,
                "session_id": req.session_id,
            },
        )
        raise HTTPException(
            status_code=400,
            detail="Your message was empty after normalization. Please try again with more detail.",
        )

    # Load / init session (unchanged)
    session = memory.get(req.session_id) or {}         
    session.setdefault("session_id", req.session_id)
    session.setdefault("history", [])
    session.setdefault("context", {})

    # Orchestrate
    try:
        result = orchestrator.route(normalized_text, session)
    except HTTPException:
        log.error(
            "http exception in handler",
            extra={
                "event": "error",
                "request_id": req_id,
                "session_id": req.session_id,
            },
            exc_info=True,
        )
        raise
    except Exception:
        log.error(
            "unexpected exception in handler",
            extra={
                "event": "error",
                "request_id": req_id,
                "session_id": req.session_id,
            },
            exc_info=True,
        )
        raise HTTPException(status_code=500, detail="Something went wrong")

    # Persist session (unchanged)
    memory.save(req.session_id, session)

    # Minimal agent result log
    log.info(
        "agent completed",
        extra={
            "event": "agent.result",
            "request_id": req_id,
            "session_id": req.session_id,
            "agent": getattr(result, "agent", None),
        },
    )

    return ChatResponse(
        response=result.response,
        agent=result.agent,
        tool_calls=result.tool_calls,
        handover=result.handover,
    )