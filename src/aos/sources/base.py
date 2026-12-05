"""Shared pieces for source connectors (Phase 1, Task 7).

Everything a connector needs that is *not* connector-specific lives here: the
normalized :class:`SearchResult`, the :class:`Connector` base class, and a small
injectable JSON-over-HTTP helper (:func:`http_json`).

The helper is the only thing that touches the network, and every connector
accepts it as a parameter, so tests inject a fake and never make real requests.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable, Optional
from urllib.parse import urlencode

USER_AGENT = "aos-sources/0.1 (+https://localhost; local research agent)"

#: Signature of the injectable HTTP-JSON function used by every connector.
HttpJson = Callable[..., Any]

#: Signature of a secret resolver (e.g. ``AppConfig.get_secret``).
SecretLookup = Callable[[str], Optional[str]]


class HttpError(RuntimeError):
    """Raised when an HTTP request fails or returns a non-2xx status."""


def http_json(
    url: str,
    *,
    method: str = "GET",
    params: Optional[dict] = None,
    headers: Optional[dict] = None,
    json_body: Optional[dict] = None,
    timeout: float = 20.0,
) -> Any:
    """Perform an HTTP request and decode a JSON response.

    Kept dependency-free (stdlib :mod:`urllib`). Raises :class:`HttpError` on
    transport failures or non-2xx responses. Injected by connectors so it can be
    faked in tests.
    """
    import urllib.error
    import urllib.request

    if params:
        sep = "&" if "?" in url else "?"
        url = f"{url}{sep}{urlencode(params)}"

    data = None
    hdrs = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    if json_body is not None:
        data = json.dumps(json_body).encode("utf-8")
        hdrs["Content-Type"] = "application/json"
    hdrs.update(headers or {})

    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
            charset = resp.headers.get_content_charset() or "utf-8"
            raw = resp.read().decode(charset, errors="replace")
    except urllib.error.HTTPError as exc:  # pragma: no cover - network dependent
        raise HttpError(f"HTTP {exc.code} for {url}") from exc
    except urllib.error.URLError as exc:  # pragma: no cover - network dependent
        raise HttpError(f"request failed for {url}: {exc.reason}") from exc

    if not raw:
        return {}
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:  # pragma: no cover
        raise HttpError(f"invalid JSON from {url}") from exc


@dataclass
class SearchResult:
    """A single normalized search hit from any connector."""

    source: str
    title: str
    url: str
    snippet: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "source": self.source,
            "title": self.title,
            "url": self.url,
            "snippet": self.snippet,
            "meta": self.meta,
        }


class Connector:
    """Base class for a source connector.

    Subclasses set :attr:`name` / :attr:`tier` / :attr:`key_env` and implement
    :meth:`search`. A connector is *available* when it is keyless or its API key
    secret is present.
    """

    name: str = "connector"
    tier: str = "compliant"
    #: Env-var name of a required secret, or ``None`` for keyless connectors.
    key_env: Optional[str] = None
    #: Human-readable note about how the connector accesses data.
    compliance: str = "public/official API"

    def unavailable_reason(
        self, secret_lookup: Optional[SecretLookup] = None
    ) -> Optional[str]:
        """Return why the connector cannot run, or ``None`` if it can.

        The base check is secret presence; subclasses (e.g. the broad tier)
        extend it with their own prerequisites.
        """
        if self.key_env is not None:
            if secret_lookup is None or not secret_lookup(self.key_env):
                return f"missing secret {self.key_env}"
        return None

    def available(self, secret_lookup: Optional[SecretLookup] = None) -> bool:
        """True if the connector can run (see :meth:`unavailable_reason`)."""
        return self.unavailable_reason(secret_lookup) is None

    def api_key(self, secret_lookup: Optional[SecretLookup]) -> Optional[str]:
        if self.key_env is None or secret_lookup is None:
            return None
        return secret_lookup(self.key_env)

    def search(
        self,
        query: str,
        *,
        limit: int = 10,
        http: HttpJson = http_json,
        secret_lookup: Optional[SecretLookup] = None,
    ) -> list[SearchResult]:
        """Run a search and return normalized results. Implemented by subclasses."""
        raise NotImplementedError
