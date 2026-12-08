from functools import lru_cache

import anthropic


@lru_cache
def get_client() -> anthropic.Anthropic:
    return anthropic.Anthropic()
