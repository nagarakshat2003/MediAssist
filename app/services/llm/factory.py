from functools import lru_cache

from app.config import LLM_PROVIDER
from app.services.llm.anthropic_strategy import AnthropicStrategy
from app.services.llm.base import LLMTriageStrategy
from app.services.llm.gemini_strategy import GeminiStrategy
from app.services.llm.ollama_strategy import OllamaStrategy

@lru_cache(maxsize=None)
def get_llm_strategy() -> LLMTriageStrategy:
    strategies = {
        "ollama": OllamaStrategy,
        "gemini": GeminiStrategy,
        "anthropic": AnthropicStrategy,
    }
    try:
        strategy_cls = strategies[LLM_PROVIDER]
    except KeyError:
        raise ValueError(
            f"Unknown LLM_PROVIDER '{LLM_PROVIDER}'. Valid options: {', '.join(strategies)}."
        )
    return strategy_cls()
