from typing import List, Optional
import ollama
from app.llm.base import LLMMessage

class OllamaProvider:
    def __init__(self, model: str = "llama3:8b", temperature: float = 0.0):
        self.model = model
        self.temperature = temperature

    def generate(self, messages: List[LLMMessage], tools: Optional[list] = None) -> str:
        formatted = [{"role": m.role, "content": m.content} for m in messages]
        response = ollama.chat(
            model=self.model,
            messages=formatted,
            options={"temperature": self.temperature},
        )
        return response["message"]["content"]
