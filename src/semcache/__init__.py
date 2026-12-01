"""Semantic Prompt Cache — offline, embedding-free LLM response caching."""

__version__ = "1.0.0"

from .cache import PromptCache, CacheResult
from .similarity import similarity

__all__ = ["PromptCache", "CacheResult", "similarity", "__version__"]
