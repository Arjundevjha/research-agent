"""Tests for multi-source search orchestrator and SSRF-guarded page extractor."""

import httpx
import pytest

from src.config import Settings
from src.extractor import PageExtractor, is_safe_url
from src.search import SearchOrchestrator, SearchResult, canonicalize_url


def test_canonicalize_url_strips_tracking_and_fragments():
    url = "https://Example.com/article/?utm_source=twitter&id=42&fbclid=abc#section-2"
    assert canonicalize_url(url) == "https://example.com/article?id=42"


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://example.com/news", True),
        ("http://arxiv.org/abs/2401.00001", True),
        ("file:///etc/passwd", False),
        ("ftp://example.com/file", False),
        ("http://127.0.0.1:8000/secret", False),
        ("http://localhost:11434/api/tags", False),
        ("http://169.254.169.254/latest/meta-data", False),
        ("http://10.0.0.5/internal", False),
        ("http://192.168.1.1/router", False),
        ("javascript:alert(1)", False),
    ],
)
def test_is_safe_url_blocks_ssrf(url: str, expected: bool):
    assert is_safe_url(url) is expected


async def test_search_orchestrator_deduplicates_and_diversifies(monkeypatch: pytest.MonkeyPatch):
    settings = Settings(_env_file=None)
    orch = SearchOrchestrator(settings)

    async def fake_ddg(query: str, max_results: int = 6):
        return [
            SearchResult(
                title="Fusion Breakthrough",
                url="https://nature.com/articles/fusion?utm_source=x",
                domain="nature.com",
                snippet="Net energy gain achieved.",
                provider="duckduckgo",
            ),
            SearchResult(
                title="Fusion Duplicate",
                url="https://nature.com/articles/fusion#top",
                domain="nature.com",
                snippet="Duplicate entry.",
                provider="duckduckgo",
            ),
            SearchResult(
                title="Fusion 2",
                url="https://nature.com/articles/fusion2",
                domain="nature.com",
                snippet="Second nature article.",
                provider="duckduckgo",
            ),
            SearchResult(
                title="Fusion 3",
                url="https://nature.com/articles/fusion3",
                domain="nature.com",
                snippet="Third nature article should be capped.",
                provider="duckduckgo",
            ),
        ]

    async def fake_wiki(query: str, max_results: int = 2):
        return [
            SearchResult(
                title="Nuclear fusion",
                url="https://en.wikipedia.org/wiki/Nuclear_fusion",
                domain="en.wikipedia.org",
                snippet="Nuclear fusion is a reaction...",
                provider="wikipedia",
            )
        ]

    async def fake_arxiv(query: str, max_results: int = 3):
        return [
            SearchResult(
                title="Tokamak Q>1 Study",
                url="https://arxiv.org/abs/2601.12345",
                domain="arxiv.org",
                snippet="Experimental Q=1.5 plasma.",
                provider="arxiv",
                published_date="2026-01-10",
                author="J. Doe",
            )
        ]

    monkeypatch.setattr(orch, "_search_duckduckgo", fake_ddg)
    monkeypatch.setattr(orch, "_search_wikipedia", fake_wiki)
    monkeypatch.setattr(orch, "_search_arxiv", fake_arxiv)

    results = await orch.search(["fusion energy"], include_arxiv=True, max_results=6)
    urls = [canonicalize_url(r.url) for r in results]
    assert len(urls) == len(set(urls))
    # Domain cap of 2 prevents 3 nature.com results from dominating
    assert sum(1 for r in results if r.domain == "nature.com") <= 2
    assert any(r.provider == "wikipedia" for r in results)
    assert any(r.provider == "arxiv" for r in results)


async def test_page_extractor_extracts_html_and_falls_back_on_403(
    monkeypatch: pytest.MonkeyPatch,
):
    extractor = PageExtractor(max_chars=200)

    html_body = (
        "<html><head><title>Solid State Batteries</title>"
        '<meta name="author" content="Jane Smith">'
        '<meta property="article:published_time" content="2026-05-01">'
        "</head><body><article><p>"
        + ("Solid-state electrolytes double energy density to 500 Wh/kg. " * 10)
        + "</p></article></body></html>"
    )

    async def fake_get(self, url, **kwargs):
        url_str = str(url)
        if "blocked.example.com" in url_str:
            return httpx.Response(403, request=httpx.Request("GET", url_str))
        return httpx.Response(
            200,
            text=html_body,
            headers={"content-type": "text/html"},
            request=httpx.Request("GET", url_str),
        )

    monkeypatch.setattr(httpx.AsyncClient, "get", fake_get)

    results = [
        SearchResult(
            title="Solid State Batteries",
            url="https://science.example.com/ssb",
            domain="science.example.com",
            snippet="Fallback snippet 1",
            provider="duckduckgo",
        ),
        SearchResult(
            title="Paywalled Paper",
            url="https://blocked.example.com/paper",
            domain="blocked.example.com",
            snippet="Clean snippet from search engine",
            provider="duckduckgo",
        ),
        SearchResult(
            title="Local SSRF Attempt",
            url="http://127.0.0.1:9000/admin",
            domain="127.0.0.1",
            snippet="Should be skipped",
            provider="duckduckgo",
        ),
    ]

    docs = await extractor.extract_all(results, max_pages=5)
    assert len(docs) == 2
    assert docs[0].idx == 1
    assert "500 Wh/kg" in docs[0].excerpt
    assert len(docs[0].excerpt) <= 220
    assert docs[1].idx == 2
    assert docs[1].excerpt == "Clean snippet from search engine"
