"""Pluggable async multi-source search orchestrator (free built-ins + optional APIs)."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

import httpx
from bs4 import BeautifulSoup
from duckduckgo_search import DDGS

from src.config import Settings

logger = logging.getLogger(__name__)

_TRACKING_PARAMS = {
    "utm_source",
    "utm_medium",
    "utm_campaign",
    "utm_term",
    "utm_content",
    "fbclid",
    "gclid",
    "ref",
    "ref_src",
    "mc_cid",
    "mc_eid",
}

_USER_AGENT = "ResearchAgent/2.0 (+https://github.com/Arjundevjha/research-agent)"


@dataclass
class SearchResult:
    """Normalized search hit from any web or academic provider."""

    title: str
    url: str
    domain: str
    snippet: str
    provider: str
    published_date: str | None = None
    author: str | None = None


def extract_domain(url: str) -> str:
    host = (urlparse(url).hostname or "").lower()
    return host.removeprefix("www.")


def canonicalize_url(url: str) -> str:
    """Normalize a URL for deduplication (lowercase host, strip tracking params & fragments)."""
    parsed = urlparse(url.strip())
    scheme = (parsed.scheme or "https").lower()
    netloc = parsed.netloc.lower()
    path = parsed.path.rstrip("/") or "/"
    if path == "/" and not parsed.query:
        path = ""
    filtered_query = [
        (k, v)
        for k, v in parse_qsl(parsed.query, keep_blank_values=False)
        if k.lower() not in _TRACKING_PARAMS
    ]
    query = urlencode(sorted(filtered_query))
    return urlunparse((scheme, netloc, path, "", query, ""))


class SearchOrchestrator:
    """Runs parallel searches across free built-in and optional configured providers."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def active_providers(self) -> list[str]:
        return self.settings.active_search_providers()

    async def _search_duckduckgo(self, query: str, max_results: int = 6) -> list[SearchResult]:
        def _run() -> list[dict]:
            with DDGS() as ddgs:
                return list(ddgs.text(query, max_results=max_results))

        try:
            raw = await asyncio.to_thread(_run)
        except Exception as exc:  # noqa: BLE001
            logger.debug("DuckDuckGo search failed for %r: %s", query, exc)
            return []

        results: list[SearchResult] = []
        for item in raw:
            url = item.get("href") or item.get("url") or ""
            if not url:
                continue
            results.append(
                SearchResult(
                    title=(item.get("title") or url).strip(),
                    url=url.strip(),
                    domain=extract_domain(url),
                    snippet=(item.get("body") or item.get("snippet") or "").strip(),
                    provider="duckduckgo",
                )
            )
        return results

    async def _search_wikipedia(self, query: str, max_results: int = 2) -> list[SearchResult]:
        params = {
            "action": "opensearch",
            "search": query,
            "limit": max_results,
            "namespace": 0,
            "format": "json",
        }
        try:
            async with httpx.AsyncClient(timeout=6.0, headers={"User-Agent": _USER_AGENT}) as http:
                resp = await http.get("https://en.wikipedia.org/w/api.php", params=params)
                if resp.status_code != 200:
                    return []
                data = resp.json()
                if not isinstance(data, list) or len(data) < 4:
                    return []
                titles, descriptions, urls = data[1], data[2], data[3]
                results: list[SearchResult] = []
                for title, desc, url in zip(titles, descriptions, urls, strict=False):
                    if not url:
                        continue
                    snippet = desc or f"Wikipedia encyclopedia article on {title}."
                    results.append(
                        SearchResult(
                            title=str(title),
                            url=str(url),
                            domain="en.wikipedia.org",
                            snippet=str(snippet),
                            provider="wikipedia",
                        )
                    )
                return results
        except (httpx.HTTPError, ValueError) as exc:
            logger.debug("Wikipedia search failed for %r: %s", query, exc)
            return []

    async def _search_arxiv(self, query: str, max_results: int = 3) -> list[SearchResult]:
        params = {
            "search_query": f"all:{query}",
            "start": 0,
            "max_results": max_results,
            "sortBy": "relevance",
        }
        try:
            async with httpx.AsyncClient(timeout=8.0, headers={"User-Agent": _USER_AGENT}) as http:
                resp = await http.get("https://export.arxiv.org/api/query", params=params)
                if resp.status_code != 200:
                    return []
                soup = BeautifulSoup(resp.text, "html.parser")
                results: list[SearchResult] = []
                for entry in soup.find_all("entry"):
                    url_tag = entry.find("id")
                    title_tag = entry.find("title")
                    summary_tag = entry.find("summary")
                    pub_tag = entry.find("published")
                    authors = [
                        a.find("name").get_text(strip=True)
                        for a in entry.find_all("author")
                        if a.find("name")
                    ]
                    if not url_tag or not title_tag:
                        continue
                    url = url_tag.get_text(strip=True)
                    title = " ".join(title_tag.get_text(strip=True).split())
                    snippet = (
                        " ".join(summary_tag.get_text(strip=True).split())[:400]
                        if summary_tag
                        else ""
                    )
                    pub_date = pub_tag.get_text(strip=True)[:10] if pub_tag else None
                    author_str = ", ".join(authors[:3]) if authors else None
                    results.append(
                        SearchResult(
                            title=title,
                            url=url,
                            domain="arxiv.org",
                            snippet=snippet,
                            provider="arxiv",
                            published_date=pub_date,
                            author=author_str,
                        )
                    )
                return results
        except (httpx.HTTPError, ValueError) as exc:
            logger.debug("arXiv search failed for %r: %s", query, exc)
            return []

    async def _search_tavily(self, query: str, max_results: int = 5) -> list[SearchResult]:
        if not self.settings.tavily_api_key.strip():
            return []
        try:
            async with httpx.AsyncClient(timeout=8.0) as http:
                resp = await http.post(
                    "https://api.tavily.com/search",
                    json={
                        "api_key": self.settings.tavily_api_key.strip(),
                        "query": query,
                        "max_results": max_results,
                    },
                )
                if resp.status_code != 200:
                    return []
                payload = resp.json()
                return [
                    SearchResult(
                        title=item.get("title") or item.get("url", ""),
                        url=item["url"],
                        domain=extract_domain(item["url"]),
                        snippet=(item.get("content") or "")[:400],
                        provider="tavily",
                        published_date=item.get("published_date"),
                    )
                    for item in payload.get("results", [])
                    if item.get("url")
                ]
        except (httpx.HTTPError, ValueError) as exc:
            logger.debug("Tavily search failed for %r: %s", query, exc)
            return []

    async def _search_brave(self, query: str, max_results: int = 5) -> list[SearchResult]:
        if not self.settings.brave_api_key.strip():
            return []
        try:
            async with httpx.AsyncClient(
                timeout=8.0,
                headers={
                    "Accept": "application/json",
                    "X-Subscription-Token": self.settings.brave_api_key.strip(),
                },
            ) as http:
                resp = await http.get(
                    "https://api.search.brave.com/res/v1/web/search",
                    params={"q": query, "count": max_results},
                )
                if resp.status_code != 200:
                    return []
                items = resp.json().get("web", {}).get("results", [])
                return [
                    SearchResult(
                        title=item.get("title") or item.get("url", ""),
                        url=item["url"],
                        domain=extract_domain(item["url"]),
                        snippet=(item.get("description") or "")[:400],
                        provider="brave",
                        published_date=item.get("page_age"),
                    )
                    for item in items
                    if item.get("url")
                ]
        except (httpx.HTTPError, ValueError) as exc:
            logger.debug("Brave search failed for %r: %s", query, exc)
            return []

    async def _search_searxng(self, query: str, max_results: int = 5) -> list[SearchResult]:
        base = self.settings.searxng_url.strip().rstrip("/")
        if not base:
            return []
        try:
            async with httpx.AsyncClient(timeout=8.0) as http:
                resp = await http.get(
                    f"{base}/search",
                    params={"q": query, "format": "json"},
                )
                if resp.status_code != 200:
                    return []
                items = resp.json().get("results", [])[:max_results]
                return [
                    SearchResult(
                        title=item.get("title") or item.get("url", ""),
                        url=item["url"],
                        domain=extract_domain(item["url"]),
                        snippet=(item.get("content") or "")[:400],
                        provider="searxng",
                        published_date=item.get("publishedDate"),
                    )
                    for item in items
                    if item.get("url")
                ]
        except (httpx.HTTPError, ValueError) as exc:
            logger.debug("SearXNG search failed for %r: %s", query, exc)
            return []

    async def search(
        self,
        queries: list[str],
        *,
        include_arxiv: bool = False,
        max_results: int = 8,
    ) -> list[SearchResult]:
        """Run all active search providers concurrently, deduplicate, and diversify domains."""
        clean_queries = [q.strip() for q in queries if q and q.strip()]
        if not clean_queries:
            return []

        coros = []
        for idx, query in enumerate(clean_queries):
            coros.append(self._search_duckduckgo(query, max_results=6))
            if idx == 0:
                coros.append(self._search_wikipedia(query, max_results=2))
                if include_arxiv:
                    coros.append(self._search_arxiv(query, max_results=3))
            if self.settings.tavily_api_key.strip():
                coros.append(self._search_tavily(query, max_results=5))
            if self.settings.brave_api_key.strip():
                coros.append(self._search_brave(query, max_results=5))
            if self.settings.searxng_url.strip():
                coros.append(self._search_searxng(query, max_results=5))

        batches = await asyncio.gather(*coros, return_exceptions=True)

        seen_urls: set[str] = set()
        domain_counts: dict[str, int] = {}
        merged: list[SearchResult] = []
        max_per_domain = 2

        for batch in batches:
            if isinstance(batch, BaseException):
                continue
            for item in batch:
                canon = canonicalize_url(item.url)
                if not canon or canon in seen_urls:
                    continue
                if domain_counts.get(item.domain, 0) >= max_per_domain:
                    continue
                seen_urls.add(canon)
                domain_counts[item.domain] = domain_counts.get(item.domain, 0) + 1
                merged.append(item)
                if len(merged) >= max_results:
                    return merged

        return merged
