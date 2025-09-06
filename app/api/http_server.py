from fastapi import FastAPI
from pydantic import BaseModel
from typing import Optional, List, Dict, Any
import os, yaml, logging

from app.core.orchestrator import OrchestratorAgent
from app.core.state import RedisStore
from app.llm import get_provider

#---------------- Logging ----------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
log = logging.getLogger("ecom-assistant")

# ---------------- Config loader ----------------
def load_config():
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
    path = os.path.join(repo_root, "config.yaml")
    print("Loading config from:", path)
    with open(path, "r") as f:
        return yaml.safe_load(f)

config = load_config()

# ---------------- Setup ----------------
llm = get_provider(config)

orchestrator = OrchestratorAgent(llm=llm)

app = FastAPI(title="E-commerce Assistant")

#memory = MemoryStore()
memory = RedisStore()

# ---------------- Request/Response models ---------------- #guardrail
class ChatRequest(BaseModel):
    session_id: str
    message: str

class ChatResponse(BaseModel):
    response: str
    agent: str
    tool_calls: Optional[List[Dict[str, Any]]] = None
    handover: Optional[str] = None

class ChatResponse(BaseModel):
    response: str
    agent: str
    tool_calls: Optional[List[Dict[str, Any]]] = None
    handover: Optional[str] = None

class SessionState(BaseModel):
    session_id: str
    history: List[Dict[str, Any]]

# ---------------- Endpoints ----------------
@app.get("/health")
def health():
    return {"ok": True}

@app.get("/session/{session_id}", response_model=SessionState)
def get_session(session_id: str):
    """Dev-only: inspect in-memory history for a session."""
    session = memory.get(session_id)
    session.setdefault("history", [])
    session.setdefault("context", {})  
    return SessionState(session_id=session_id, history=session.get("history", []))

@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    session = memory.get(req.session_id)
    log.info(f"[{req.session_id}] ← user: {req.message}")

    try:
        result = orchestrator.route(req.message, session)
    except Exception as e:
        log.exception(f"[{req.session_id}] orchestrator error")
        result = type("R", (), {
            "response": "Sorry, something went wrong processing your request.",
            "agent": "Orchestrator",
            "tool_calls": [],
            "handover": None
        })()

    # persist assistant message
    session["history"].append({"role": "assistant", "content": result.response})
    memory.save(req.session_id, session)
    
    log.info(
        f"[{req.session_id}] → agent={result.agent}"
        + (f" handover='{result.handover}'" if result.handover else "")
        + f" hist_len={len(session['history'])}"
    )

    return ChatResponse(
        response=result.response,
        agent=result.agent,
        tool_calls=result.tool_calls,
        handover=result.handover,
    )