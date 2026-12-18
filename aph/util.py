"""Shared helpers: domain normalisation, HTTP, and an append-only JSONL cache."""
from __future__ import annotations

import ipaddress
import json
import threading
from pathlib import Path
from urllib.parse import urlsplit

import requests
import tldextract
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from .config import UA

# ICANN suffixes only, matching how the Common Crawl domain graph aggregates hosts.
_extract = tldextract.TLDExtract(include_psl_private_domains=False)


def host_of(url: str) -> str | None:
    try:
        host = urlsplit(url.strip()).hostname
    except ValueError:
        return None
    return host


def registered_domain(host: str | None) -> str | None:
    """eTLD+1 in lowercase punycode, or None for IPs and invalid hosts."""
    if not host:
        return None
    host = host.strip().lower().rstrip(".")
    try:
        ipaddress.ip_address(host.strip("[]"))
        return None
    except ValueError:
        pass
    try:
        host = host.encode("idna").decode("ascii")
    except UnicodeError:
        return None
    ext = _extract(host)
    if not ext.suffix or not ext.domain:
        return None
    return f"{ext.domain}.{ext.suffix}"


def split_domain(domain: str) -> tuple[str, str]:
    """('example', 'co.uk') for 'example.co.uk'."""
    ext = _extract(domain)
    return ext.domain, ext.suffix


def session(retries: int = 4, retry_statuses=(429, 500, 502, 503, 504)) -> requests.Session:
    """Retries with short exponential backoff. Retry-After is ignored: some registries send
    values of an hour or more, which would stall a whole worker pool."""
    s = requests.Session()
    s.headers["User-Agent"] = UA
    retry = Retry(total=retries, backoff_factor=1.5, status_forcelist=list(retry_statuses),
                  allowed_methods=["GET"], respect_retry_after_header=False, raise_on_status=False)
    adapter = HTTPAdapter(max_retries=retry, pool_maxsize=64)
    s.mount("https://", adapter)
    s.mount("http://", adapter)
    return s


def download(url: str, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    with session().get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    tmp.replace(path)
    return path


class JsonlCache:
    """Thread-safe {key: record} store persisted as JSON lines; later lines win."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.data: dict[str, dict] = {}
        if self.path.exists():
            with open(self.path) as f:
                for line in f:
                    if line.strip():
                        rec = json.loads(line)
                        self.data[rec["key"]] = rec
        self._lock = threading.Lock()
        self._fh = open(self.path, "a")

    def __contains__(self, key: str) -> bool:
        return key in self.data

    def get(self, key: str, default=None):
        return self.data.get(key, default)

    def put(self, key: str, rec: dict) -> None:
        rec = {"key": key, **rec}
        with self._lock:
            self.data[key] = rec
            self._fh.write(json.dumps(rec) + "\n")
            self._fh.flush()

    def close(self) -> None:
        self._fh.close()
