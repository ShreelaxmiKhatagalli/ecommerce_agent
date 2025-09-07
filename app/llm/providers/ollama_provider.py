from typing import List, Optional
from ollama import Client
from app.llm.base import LLMMessage
from app.core.config import load_config

config = load_config()
ollama_config = config.get("ollama", {})

class OllamaProvider:
    def __init__(self, model: str = "llama3.1:8b", temperature: float = 0.0):
        self.model = ollama_config.get("model", model)
        self.client = Client(host=ollama_config.get("base_url", "http://ollama:11434"))
        self.temperature = temperature

    def generate(self, messages: List[LLMMessage], tools: Optional[list] = None) -> str:
        formatted = [{"role": m.role, "content": m.content} for m in messages]
        response = self.client.chat(
            model=self.model,
            messages=formatted,
            options={"temperature": self.temperature},
        )
        return response["message"]["content"]
