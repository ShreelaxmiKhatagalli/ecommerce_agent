from typing import Protocol, List, Optional
from pydantic import BaseModel

class LLMMessage(BaseModel):
    role: str   # "system" | "user" | "assistant"
    content: str

class LLMProvider(Protocol):
    def generate(
        self,
        messages: List[LLMMessage],
        tools: Optional[list] = None
    ) -> str:
        """Takes a list of messages and returns the assistant’s reply as text."""
        ...
