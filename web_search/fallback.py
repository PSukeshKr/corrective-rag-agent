"""DuckDuckGo web search fallback for INCORRECT retrieval verdicts."""

from __future__ import annotations

import logging
from typing import Any, Callable

from models.schemas import WebSearchResult

logger = logging.getLogger(__name__)


def _default_ddgs_factory() -> Any:
    """Import DDGS from ddgs or duckduckgo_search."""
    try:
        from ddgs import DDGS  # type: ignore[import-not-found]
    except ImportError:
        from duckduckgo_search import DDGS
    return DDGS()


class WebSearchFallback:
    """Queries DuckDuckGo when local retrieval is graded INCORRECT."""

    def __init__(
        self,
        max_results: int = 5,
        client_factory: Callable[[], Any] | None = None,
    ) -> None:
        if max_results < 1:
            raise ValueError("max_results must be >= 1")
        self.max_results = max_results
        self._client_factory = client_factory or _default_ddgs_factory

    def search(self, query: str) -> list[WebSearchResult]:
        """Return normalized web search snippets, or an empty list on failure/no hits."""
        if not query.strip():
            return []

        results: list[WebSearchResult] = []
        try:
            with self._client_factory() as ddgs:
                for item in ddgs.text(query, max_results=self.max_results):
                    body = (item.get("body") or "").strip()
                    if not body:
                        continue
                    results.append(
                        WebSearchResult(
                            text=body,
                            title=(item.get("title") or "").strip(),
                            url=(item.get("href") or "").strip(),
                        )
                    )
        except Exception as exc:
            logger.warning("DuckDuckGo search failed for query=%r: %s", query, exc)
            return []

        return results
