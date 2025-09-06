import re
from typing import Dict, Optional, Tuple

ORDER_ID_RE = re.compile(r"\bORD-\d{4}\b", re.IGNORECASE)

def extract_order_id(message: str, session: Dict) -> Tuple[Optional[str], Optional[str]]:
    """
    Returns (order_id, error_message).
    If error_message is not None, the caller should respond with it.
    Saves `last_order_id` in session context when an ID is resolved.
    """
    context = session.setdefault("context", {})
    text = (message or "").strip()
    ids = ORDER_ID_RE.findall(text)

    if len(ids) > 1:
        uniq = sorted({i.upper() for i in ids})
        return None, f"I found multiple order IDs: {', '.join(uniq)}. Which one should I use?"

    if len(ids) == 1:
        order_id = ids[0].upper()
    else:
        order_id = context.get("last_order_id")
        if not order_id:
            return None, "Sure—what’s your order ID? It should look like ORD-1234."

    # remember for future turns
    context["last_order_id"] = order_id
    return order_id, None
