"""Tests for multi-source search orchestrator and SSRF-guarded page extractor."""

import socket
from contextlib import asynccontextmanager

import httpx
import pytest

from src.config import Settings
from src.extractor import _MAX_BODY_BYTES, PageExtractor, is_safe_url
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
        ("http://[::1]:8000/secret", False),
        ("http://localhost:11434/api/tags", False),
        ("http://169.254.169.254/latest/meta-data", False),
        ("http://10.0.0.5/internal", False),
        ("http://192.168.1.1/router", False),
        ("http://127.0.0.1.nip.io/secret", False),
        ("http://localtest.me/admin", False),
        ("http://ipv6-loopback.example.com/", False),
        ("http://unresolvable.invalid/page", False),
        ("javascript:alert(1)", False),
    ],
)
def test_is_safe_url_blocks_ssrf(
    url: str, expected: bool, monkeypatch: pytest.MonkeyPatch
):
    dns_map = {
        "example.com": [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 0))],
        "arxiv.org": [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("128.84.21.199", 0))],
        "127.0.0.1.nip.io": [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 0))],
        "localtest.me": [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 0))],
        "ipv6-loopback.example.com": [
            (socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("::1", 0, 0, 0))
        ],
    }

    def fake_getaddrinfo(host, port, *args, **kwargs):
        if host in dns_map:
            return dns_map[host]
        raise socket.gaierror(8, "nodename nor servname provided")

    monkeypatch.setattr("src.extractor.socket.getaddrinfo", fake_getaddrinfo)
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

    def fake_getaddrinfo(host, port, *args, **kwargs):
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 0))]

    @asynccontextmanager
    async def fake_stream(self, method, url, **kwargs):
        url_str = str(url)
        if "blocked.example.com" in url_str:
            yield httpx.Response(403, request=httpx.Request(method, url_str))
            return
        yield httpx.Response(
            200,
            text=html_body,
            headers={"content-type": "text/html"},
            request=httpx.Request(method, url_str),
        )

    monkeypatch.setattr("src.extractor.socket.getaddrinfo", fake_getaddrinfo)
    monkeypatch.setattr(httpx.AsyncClient, "stream", fake_stream)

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


async def test_page_extractor_blocks_ssrf_redirect(monkeypatch: pytest.MonkeyPatch):
    extractor = PageExtractor(max_chars=200)
    requested_urls: list[str] = []

    def fake_getaddrinfo(host, port, *args, **kwargs):
        if host == "public.example.com":
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 0))]
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 0))]

    @asynccontextmanager
    async def fake_stream(self, method, url, **kwargs):
        url_str = str(url)
        requested_urls.append(url_str)
        yield httpx.Response(
            302,
            headers={"location": "http://127.0.0.1:8080/internal-admin"},
            request=httpx.Request(method, url_str),
        )

    monkeypatch.setattr("src.extractor.socket.getaddrinfo", fake_getaddrinfo)
    monkeypatch.setattr(httpx.AsyncClient, "stream", fake_stream)

    results = [
        SearchResult(
            title="Redirecting Page",
            url="https://public.example.com/go",
            domain="public.example.com",
            snippet="Safe fallback snippet",
            provider="duckduckgo",
        )
    ]

    docs = await extractor.extract_all(results, max_pages=3)
    assert len(docs) == 1
    assert docs[0].excerpt == "Safe fallback snippet"
    assert requested_urls == ["https://public.example.com/go"]


async def test_page_extractor_caps_streaming_body_at_max_bytes(
    monkeypatch: pytest.MonkeyPatch,
):
    extractor = PageExtractor(max_chars=200)
    chunks_yielded = 0

    def fake_getaddrinfo(host, port, *args, **kwargs):
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 0))]

    class FakeLargeResponse:
        status_code = 200
        is_redirect = False
        encoding = "utf-8"

        def __init__(self) -> None:
            self.headers = {"content-type": "text/html"}

        async def aiter_bytes(self):
            nonlocal chunks_yielded
            chunk = b"<p>" + (b"A" * 512 * 1024) + b"</p>"
            for _ in range(10):
                chunks_yielded += 1
                yield chunk

    @asynccontextmanager
    async def fake_stream(self, method, url, **kwargs):
        yield FakeLargeResponse()

    monkeypatch.setattr("src.extractor.socket.getaddrinfo", fake_getaddrinfo)
    monkeypatch.setattr(httpx.AsyncClient, "stream", fake_stream)

    results = [
        SearchResult(
            title="Huge Page",
            url="https://huge.example.com/page",
            domain="huge.example.com",
            snippet="Fallback",
            provider="duckduckgo",
        )
    ]

    docs = await extractor.extract_all(results, max_pages=2)
    assert len(docs) == 1
    # 512 KiB chunks should stop at ~4 chunks (2 MiB), well before all 10 chunks
    assert chunks_yielded <= (_MAX_BODY_BYTES // (512 * 1024)) + 1
    assert chunks_yielded < 10
