"""Concurrent, SSRF-guarded webpage fetcher and clean article extractor."""

from __future__ import annotations

import asyncio
import ipaddress
import logging
import socket
from dataclasses import asdict, dataclass
from urllib.parse import urljoin, urlparse

import httpx
import trafilatura
from bs4 import BeautifulSoup

from src.search import SearchResult

logger = logging.getLogger(__name__)

_BLOCKED_HOSTS = {"localhost", "localhost.localdomain", "0.0.0.0"}
_BLOCKED_SUFFIXES = (".local", ".internal", ".localhost")
_MAX_BODY_BYTES = 2 * 1024 * 1024
_MAX_REDIRECTS = 5
_USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0.0.0 Safari/537.36"
)


@dataclass
class SourceDocument:
    """Extracted source ready for citation-grounded synthesis and UI display."""

    idx: int
    title: str
    url: str
    domain: str
    snippet: str
    excerpt: str
    author: str | None = None
    published_date: str | None = None
    provider: str = "web"

    def to_dict(self) -> dict:
        return asdict(self)


def _is_safe_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Return True only if an IP address is publicly routable."""
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        return _is_safe_ip(ip.ipv4_mapped)
    return not (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def is_safe_url(url: str) -> bool:
    """Reject non-HTTP(S) schemes and localhost/private/link-local IP targets (SSRF guard)."""
    try:
        parsed = urlparse(url.strip())
    except ValueError:
        return False

    if parsed.scheme.lower() not in {"http", "https"}:
        return False

    host = (parsed.hostname or "").strip().lower()
    if not host or host in _BLOCKED_HOSTS or host.endswith(_BLOCKED_SUFFIXES):
        return False

    try:
        ip = ipaddress.ip_address(host)
        return _is_safe_ip(ip)
    except ValueError:
        # Hostname, not an IP literal; require at least one dot (public FQDN)
        if "." not in host:
            return False

    try:
        addr_infos = socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)
    except OSError:
        return False

    if not addr_infos:
        return False

    for info in addr_infos:
        sockaddr = info[4]
        try:
            resolved_ip = ipaddress.ip_address(sockaddr[0])
        except ValueError:
            return False
        if not _is_safe_ip(resolved_ip):
            return False

    return True


def _extract_html_text(html: str, max_chars: int) -> tuple[str, str | None, str | None, str | None]:
    """Extract clean article text and optional (title, author, published_date)."""
    text = ""
    try:
        extracted = trafilatura.extract(
            html,
            include_comments=False,
            include_tables=True,
            no_fallback=False,
        )
        if extracted:
            text = extracted.strip()
    except Exception as exc:  # noqa: BLE001
        logger.debug("trafilatura extraction failed: %s", exc)

    soup = BeautifulSoup(html, "html.parser")
    title = soup.title.get_text(strip=True) if soup.title else None

    author: str | None = None
    author_meta = soup.find("meta", attrs={"name": "author"})
    if author_meta and author_meta.get("content"):
        author = str(author_meta.get("content")).strip()

    pub_date: str | None = None
    for attr in ("article:published_time", "pubdate", "publishdate", "date"):
        tag = soup.find("meta", attrs={"property": attr}) or soup.find("meta", attrs={"name": attr})
        if tag and tag.get("content"):
            pub_date = str(tag.get("content")).strip()[:10]
            break

    if not text:
        for junk in soup(["script", "style", "nav", "footer", "header", "aside", "noscript"]):
            junk.decompose()
        text = " ".join(soup.get_text(separator=" ", strip=True).split())

    if len(text) > max_chars:
        text = text[:max_chars].rsplit(" ", 1)[0].rstrip() + "..."

    return text, title, author, pub_date


class PageExtractor:
    """Concurrently fetches and cleans search results into bounded SourceDocuments."""

    def __init__(self, max_chars: int = 1200, timeout: float = 8.0) -> None:
        self.max_chars = max_chars
        self.timeout = timeout

    async def _fetch_one(
        self,
        http: httpx.AsyncClient,
        result: SearchResult,
        max_chars: int,
    ) -> tuple[str, str | None, str | None, str | None]:
        current_url = result.url
        try:
            for _ in range(_MAX_REDIRECTS + 1):
                if not await asyncio.to_thread(is_safe_url, current_url):
                    return result.snippet, None, None, None

                async with http.stream("GET", current_url) as resp:
                    if resp.is_redirect and "location" in resp.headers:
                        next_url = urljoin(current_url, resp.headers["location"])
                        if not await asyncio.to_thread(is_safe_url, next_url):
                            return result.snippet, None, None, None
                        current_url = next_url
                        continue

                    if resp.status_code != 200:
                        return result.snippet, None, None, None

                    content_type = resp.headers.get("content-type", "").lower()
                    if "html" not in content_type and "text/plain" not in content_type:
                        return result.snippet, None, None, None

                    body = bytearray()
                    async for chunk in resp.aiter_bytes():
                        remaining = _MAX_BODY_BYTES - len(body)
                        if remaining <= 0:
                            break
                        body.extend(chunk[:remaining])
                        if len(body) >= _MAX_BODY_BYTES:
                            break

                    encoding = resp.encoding or "utf-8"
                    html = body.decode(encoding, errors="replace")
                    text, title, author, pub_date = await asyncio.to_thread(
                        _extract_html_text, html, max_chars
                    )
                    return (text or result.snippet), title, author, pub_date

            return result.snippet, None, None, None
        except (httpx.HTTPError, ValueError) as exc:
            logger.debug("Fetch failed for %s: %s", result.url, exc)
            return result.snippet, None, None, None

    async def extract_all(
        self,
        results: list[SearchResult],
        *,
        max_pages: int = 6,
        max_chars: int | None = None,
    ) -> list[SourceDocument]:
        """Extract clean excerpts concurrently for safe URLs, falling back to snippets."""
        char_budget = max_chars or self.max_chars
        safety_checks = await asyncio.gather(
            *(asyncio.to_thread(is_safe_url, r.url) for r in results)
        )
        safe_results = [
            r for r, safe in zip(results, safety_checks, strict=False) if safe
        ][:max_pages]
        if not safe_results:
            return []

        async with httpx.AsyncClient(
            timeout=self.timeout,
            follow_redirects=False,
            headers={"User-Agent": _USER_AGENT},
        ) as http:
            fetched = await asyncio.gather(
                *(self._fetch_one(http, r, char_budget) for r in safe_results),
                return_exceptions=True,
            )

        docs: list[SourceDocument] = []
        for idx, (res, item) in enumerate(zip(safe_results, fetched, strict=False), start=1):
            if isinstance(item, BaseException):
                excerpt, title, author, pub_date = res.snippet, None, None, None
            else:
                excerpt, title, author, pub_date = item

            clean_excerpt = (excerpt or res.snippet or res.title).strip()
            if len(clean_excerpt) > char_budget + 20:
                clean_excerpt = clean_excerpt[:char_budget].rstrip() + "..."

            docs.append(
                SourceDocument(
                    idx=idx,
                    title=res.title or title or res.url,
                    url=res.url,
                    domain=res.domain,
                    snippet=res.snippet or clean_excerpt[:220],
                    excerpt=clean_excerpt,
                    author=res.author or author,
                    published_date=res.published_date or pub_date,
                    provider=res.provider,
                )
            )
        return docs
