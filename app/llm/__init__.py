from typing import Optional
from app.llm.base import LLMProvider
from app.llm.providers.ollama_provider import OllamaProvider
from app.llm.providers.openai_provider import OpenAIProvider

def get_provider(config: dict) -> LLMProvider:
    name = config["default_provider"]

    if name == "ollama":
        oconf = config["ollama"]
        return OllamaProvider(
            model=oconf["model"],
            temperature=oconf.get("temperature", 0.0),
        )

    elif name == "openai":
        oconf = config["openai"]
        return OpenAIProvider(
            api_key=oconf["api_key"],
            model=oconf.get("model", "gpt-4o-mini"),
            temperature=oconf.get("temperature", 0.0),
        )

    else:
        raise ValueError(f"Unknown provider: {name}")
