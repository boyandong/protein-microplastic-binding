"""Small HTTP client with an on-disk cache.

Retrieval is cached for three reasons: repeated runs must be reproducible, the
scientific record must show exactly what was fetched, and a slow or unavailable
remote service must degrade to "cached" or "unavailable" rather than to a
silently different answer.
"""

from __future__ import annotations

import hashlib
import json
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_TIMEOUT_S = 30.0
USER_AGENT = "moringa-psbinder/0.2 (research tool; retrieval-first evidence layer)"


@dataclass
class FetchResult:
    url: str
    ok: bool
    status: int | None
    text: str = ""
    error: str = ""
    from_cache: bool = False
    fetched_at_utc: str = ""
    cache_path: str = ""

    @property
    def available(self) -> bool:
        return self.ok and bool(self.text)


@dataclass
class HttpCache:
    """Content-addressed HTTP cache under a single directory."""

    directory: Path
    offline: bool = False
    timeout_s: float = DEFAULT_TIMEOUT_S
    refreshes: list[str] = field(default_factory=list)
    misses: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.directory = Path(self.directory)

    def _key(self, method: str, url: str, body: bytes | None, accept: str) -> str:
        digest = hashlib.sha256()
        digest.update(method.encode("utf-8"))
        digest.update(b"|")
        digest.update(url.encode("utf-8"))
        digest.update(b"|")
        if body:
            digest.update(body)
        digest.update(b"|")
        digest.update(accept.encode("utf-8"))
        return digest.hexdigest()[:32]

    def path_for(self, method: str, url: str, body: bytes | None, accept: str) -> Path:
        return self.directory / f"{self._key(method, url, body, accept)}.json"

    def get(
        self,
        url: str,
        *,
        accept: str = "application/json",
        refresh: bool = False,
        timeout_s: float | None = None,
    ) -> FetchResult:
        return self.request("GET", url, accept=accept, refresh=refresh, timeout_s=timeout_s)

    def post(
        self,
        url: str,
        payload: str,
        *,
        content_type: str = "text/plain",
        accept: str = "application/json",
        refresh: bool = False,
        timeout_s: float | None = None,
    ) -> FetchResult:
        return self.request(
            "POST", url,
            body=payload.encode("utf-8"),
            content_type=content_type,
            accept=accept,
            refresh=refresh,
            timeout_s=timeout_s,
        )

    def request(
        self,
        method: str,
        url: str,
        *,
        body: bytes | None = None,
        content_type: str = "text/plain",
        accept: str = "application/json",
        refresh: bool = False,
        timeout_s: float | None = None,
    ) -> FetchResult:
        cache_path = self.path_for(method, url, body, accept)
        if cache_path.is_file() and not refresh:
            try:
                record = json.loads(cache_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                record = None
            if isinstance(record, dict) and "text" in record:
                return FetchResult(
                    url=url,
                    ok=bool(record.get("ok", True)),
                    status=record.get("status"),
                    text=record.get("text", ""),
                    error=record.get("error", ""),
                    from_cache=True,
                    fetched_at_utc=record.get("fetched_at_utc", ""),
                    cache_path=str(cache_path),
                )
        if self.offline:
            self.misses.append(url)
            return FetchResult(
                url=url,
                ok=False,
                status=None,
                error="offline mode: no cached response and network access is disabled",
                cache_path=str(cache_path),
            )

        request = urllib.request.Request(url, method=method, data=body)
        request.add_header("User-Agent", USER_AGENT)
        request.add_header("Accept", accept)
        if body is not None:
            request.add_header("Content-Type", content_type)
        error = ""
        status: int | None = None
        text = ""
        ok = False
        try:
            with urllib.request.urlopen(request, timeout=timeout_s or self.timeout_s) as response:  # noqa: S310
                status = response.status
                text = response.read().decode("utf-8", errors="replace")
                ok = 200 <= (status or 0) < 300
        except urllib.error.HTTPError as exc:
            status = exc.code
            error = f"HTTP {exc.code}: {exc.reason}"
            try:
                text = exc.read().decode("utf-8", errors="replace")
            except OSError:
                text = ""
        except (urllib.error.URLError, OSError, ValueError) as exc:
            error = f"{type(exc).__name__}: {exc}"

        fetched_at = datetime.now(timezone.utc).isoformat()
        self.directory.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(
            json.dumps(
                {
                    "url": url,
                    "method": method,
                    "status": status,
                    "ok": ok,
                    "text": text,
                    "error": error,
                    "fetched_at_utc": fetched_at,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        self.refreshes.append(url)
        return FetchResult(
            url=url,
            ok=ok,
            status=status,
            text=text,
            error=error,
            from_cache=False,
            fetched_at_utc=fetched_at,
            cache_path=str(cache_path),
        )

    def get_bytes(self, url: str, *, refresh: bool = False, timeout_s: float | None = None) -> tuple[bytes, str]:
        """Fetch a non-JSON resource (a PDB file) and cache it as raw bytes."""
        cache_path = self.directory / f"{self._key('GETBYTES', url, None, 'application/octet-stream')}.bin"
        if cache_path.is_file() and not refresh:
            return cache_path.read_bytes(), str(cache_path)
        if self.offline:
            self.misses.append(url)
            return b"", ""
        request = urllib.request.Request(url, method="GET")
        request.add_header("User-Agent", USER_AGENT)
        try:
            with urllib.request.urlopen(request, timeout=timeout_s or self.timeout_s) as response:  # noqa: S310
                payload = response.read()
        except (urllib.error.URLError, OSError, ValueError) as exc:
            self.misses.append(f"{url} ({type(exc).__name__})")
            return b"", ""
        self.directory.mkdir(parents=True, exist_ok=True)
        cache_path.write_bytes(payload)
        self.refreshes.append(url)
        return payload, str(cache_path)


def quote(value: str) -> str:
    return urllib.parse.quote(value, safe="")
