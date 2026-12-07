"""Unit tests for WebSearchFallback."""

from typing import Any

from web_search.fallback import WebSearchFallback


class FakeDDGS:
    def __init__(self, items: list[dict[str, str]] | None = None, fail: bool = False) -> None:
        self._items = items or []
        self._fail = fail

    def __enter__(self) -> "FakeDDGS":
        return self

    def __exit__(self, *args: Any) -> None:
        return None

    def text(self, query: str, max_results: int = 5) -> list[dict[str, str]]:
        if self._fail:
            raise RuntimeError("Network timeout")
        return self._items[:max_results]


def test_web_search_normalizes_and_filters_empty_bodies() -> None:
    items = [
        {"body": "Paris is in France.", "title": "Paris", "href": "https://example.com/1"},
        {"body": "   ", "title": "Empty", "href": "https://example.com/2"},
    ]
    ws = WebSearchFallback(max_results=5, client_factory=lambda: FakeDDGS(items))
    results = ws.search("Paris")

    assert len(results) == 1
    assert results[0].text == "Paris is in France."
    assert results[0].url == "https://example.com/1"


def test_web_search_returns_empty_list_on_exception() -> None:
    ws = WebSearchFallback(max_results=3, client_factory=lambda: FakeDDGS(fail=True))
    assert ws.search("anything") == []
