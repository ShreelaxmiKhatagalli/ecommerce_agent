from typing import List, Optional
from openai import OpenAI
from app.llm.base import LLMMessage

class OpenAIProvider:
    def __init__(self, api_key: str, model: str = "gpt-4o-mini", temperature: float = 0.0):
        self.client = OpenAI(api_key=api_key)
        self.model = model
        self.temperature = temperature

    def generate(self, messages: List[LLMMessage], tools: Optional[list] = None) -> str:
        """
        Sends messages to OpenAI's chat completion API and returns assistant text.
        Tools are ignored in this first version (we’ll add later if needed).
        """
        formatted = [{"role": m.role, "content": m.content} for m in messages]

        response = self.client.chat.completions.create(
            model=self.model,
            messages=formatted,
            temperature=self.temperature,
        )

        # response.choices[0].message is an object with .content
        return response.choices[0].message.content
