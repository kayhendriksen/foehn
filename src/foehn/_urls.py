"""Trusted URL validation helpers for MeteoSwiss/STAC endpoints."""

from __future__ import annotations

import re
from pathlib import PurePosixPath, PureWindowsPath
from urllib.parse import urlparse, urlsplit, urlunsplit

STAC_DOMAINS = frozenset({"data.geo.admin.ch"})
DOWNLOAD_DOMAINS = frozenset({"data.geo.admin.ch", "opendata.swiss", "rgw.cscs.ch"})

# Never valid in a URL, and read differently by urllib.parse and by urllib3: with
# a backslash before the "@", the first sees an allowlisted host and the second
# connects somewhere else. urllib.parse also drops tabs and newlines silently.
_AMBIGUOUS_URL_CHARACTERS = re.compile(r"[\\\x00-\x20\x7f]")


def safe_url(url: str) -> str:
    """The diagnostic form of a URL, without userinfo, query or fragment."""
    try:
        parsed = urlsplit(url)
        return urlunsplit((parsed.scheme, parsed.netloc.rsplit("@", 1)[-1], parsed.path, "", ""))
    except ValueError:
        return "<invalid URL>"


def redact_urls(message: str) -> str:
    """Redact full URLs repeated inside a downstream diagnostic message.

    Not enough for requests/urllib3 errors, which can also name a relative path with a token
    in it. Their messages must never become FetchError text.
    """
    return re.sub(r"\b[a-zA-Z][a-zA-Z0-9+.-]*://[^\s<>\"']+", lambda match: safe_url(match.group()), message)


def _validate_https_url(url: str, allowed_domains: frozenset[str], label: str) -> str:
    if _AMBIGUOUS_URL_CHARACTERS.search(url):
        raise ValueError(f"Untrusted {label} URL: {safe_url(url)!r}")
    try:
        parsed = urlparse(url)
    except ValueError:
        raise ValueError(f"Untrusted {label} URL: {safe_url(url)!r}") from None
    if parsed.scheme != "https" or parsed.hostname not in allowed_domains:
        raise ValueError(f"Untrusted {label} URL: {safe_url(url)!r}")
    return url


def validate_stac_url(url: str) -> str:
    """Raise ValueError if *url* is not a trusted STAC API URL."""
    return _validate_https_url(url, STAC_DOMAINS, "STAC")


def validate_download_href(href: str) -> str:
    """Raise ValueError if *href* is not a trusted download URL."""
    return _validate_https_url(href, DOWNLOAD_DOMAINS, "download")


def _clean_href(href: str) -> str:
    """Return *href* without its query string or fragment.

    An href can carry a query (``?token=...``), so remove it before looking at the suffix or name.
    """
    return href.split("#", 1)[0].split("?", 1)[0]


def asset_filename(href: str) -> str:
    """Return just the filename of an asset href, ignoring any query string."""
    return _clean_href(href).rsplit("/", 1)[-1]


def names_a_file(href: object) -> bool:
    """Whether *href* is an address that ends in a file name foehn can use."""
    if not isinstance(href, str) or _AMBIGUOUS_URL_CHARACTERS.search(href):
        return False
    try:
        path = urlsplit(href).path
    except ValueError:
        return False
    return is_plain_filename(asset_filename(path))


def is_plain_filename(name: str) -> bool:
    r"""Whether *name* is one ordinary file name, safe to join onto a directory on any OS.

    Upstream chooses the name, and it is joined onto Bronze. On Windows ``..\..\evil.csv``
    and ``C:evil.csv`` would lead elsewhere. A leading dot is refused because foehn's own
    markers start with one.
    """
    if not name or name.startswith(".") or "\0" in name:
        return False
    return PurePosixPath(name).name == name and PureWindowsPath(name).name == name
