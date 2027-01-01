"""Available adapters by tool."""

from .deepseek import DeepSeekAdapter

SEARCH_ADAPTERS = {"deepseek": DeepSeekAdapter}
FETCH_ADAPTERS = {"deepseek": DeepSeekAdapter}
