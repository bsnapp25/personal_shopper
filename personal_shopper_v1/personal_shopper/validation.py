"""Stage: Validation. Checks raw user input before anything expensive runs."""
from __future__ import annotations

import re
from urllib.parse import urlparse

from . import config
from .contracts import AddRequest

# /dp/ASIN, /gp/product/ASIN, /gp/aw/d/ASIN (mobile), /exec/obidos/ASIN/ASIN
ASIN_RE = re.compile(
    r"/(?:dp|gp/product|gp/aw/d|exec/obidos/asin|o/asin)/([A-Za-z0-9]{10})(?:[/?#]|$)",
    re.IGNORECASE,
)
DOMAIN_RE = re.compile(r"^[a-z0-9]([a-z0-9-]*[a-z0-9])?(\.[a-z0-9]([a-z0-9-]*[a-z0-9])?)+$")


class ValidationError(ValueError):
    def __init__(self, field: str, message: str):
        self.field = field
        self.message = message
        super().__init__(f"{field}: {message}")


def normalize_category(category) -> str:
    if not isinstance(category, str) or not category.strip():
        raise ValidationError("category", f"is required (one of {', '.join(config.ALLOWED_CATEGORIES)})")
    cat = category.strip().capitalize()
    if cat not in config.ALLOWED_CATEGORIES:
        raise ValidationError(
            "category", f"{category!r} is not allowed; use one of {', '.join(config.ALLOWED_CATEGORIES)}")
    return cat


def validate_add_request(url, category) -> AddRequest:
    """Input -> Validation. Returns an AddRequest or raises ValidationError."""
    if not isinstance(url, str):
        raise ValidationError("url", f"expected text, got {type(url).__name__}")
    url = url.strip()
    if not url:
        raise ValidationError("url", "is required")
    if len(url) > config.MAX_URL_LEN:
        raise ValidationError("url", f"is {len(url)} chars; max is {config.MAX_URL_LEN}")
    cat = normalize_category(category)

    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ValidationError("url", "must start with https://")
    host = (parsed.hostname or "").lower()
    if host in config.AMAZON_SHORT_HOSTS:
        raise ValidationError(
            "url", "short links (amzn.to, a.co) are not supported yet; open it and copy the full amazon.com URL")
    if not (host == "amazon.com" or host.endswith(".amazon.com")):
        raise ValidationError("url", f"only amazon.com product links are accepted (got host {host or 'none'!r})")
    m = ASIN_RE.search(parsed.path)
    if not m:
        raise ValidationError("url", "no product ID (ASIN) found; expected a link containing /dp/XXXXXXXXXX")
    asin = m.group(1).upper()
    return AddRequest(
        url=f"https://www.amazon.com/dp/{asin}", category=cat, asin=asin, original_url=url,
    ).check()


def normalize_domain(text) -> str:
    """'https://www.Target.com/some/path' -> 'target.com'. Raises ValidationError."""
    if not isinstance(text, str) or not text.strip():
        raise ValidationError("domain", "is required")
    t = text.strip().lower()
    if "://" not in t:
        t = "https://" + t
    host = urlparse(t).hostname or ""
    if host.startswith("www."):
        host = host[4:]
    if not DOMAIN_RE.match(host):
        raise ValidationError("domain", f"{text!r} is not a valid domain")
    return host


def host_matches(host: str, domain: str) -> bool:
    host = (host or "").lower()
    return host == domain or host.endswith("." + domain)
