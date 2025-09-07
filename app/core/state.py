import json
from typing import Dict, Any
import redis

class MemoryStore:
    """
    V0: in-memory only, not persistent, not shared between instances.
    In a real system, you'd use a database or distributed cache.
    """
    def __init__(self):
        self._store: Dict[str, Dict[str, Any]] = {}

    def get(self, session_id: str) -> Dict[str, Any]:
        if session_id not in self._store:
            self._store[session_id] = {"history": []}
        return self._store[session_id]
    
"""
Example session state stored in Redis:
{
  "history": [
    {"role": "user", "content": "track ORD-4567"},
    {"role": "assistant", "content": "Status for ORD-4567: shipped."}
  ],
  "context": {
    "last_order_id": "ORD-4567"
  }
}

"""
class RedisStore:
    """
    Simple Redis-based session store.
    Assumes Redis is running locally without auth.
    """
    
    def __init__(self, host="localhost", port=6379, db=0):
        self.r = redis.Redis(host=host, port=port, db=db, decode_responses=True)

    def get(self, session_id: str) -> Dict[str, Any]:
        key = f"session:{session_id}"
        raw = self.r.get(key)
        if raw:
            session = json.loads(raw)
        else:
            session = {"history": []}
        return session

    def save(self, session_id: str, session: Dict[str, Any]):
        key = f"session:{session_id}"
        self.r.set(key, json.dumps(session))

