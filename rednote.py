"""Resolve public RedNote share links to the MP4 advertised by the post."""

import re
from html.parser import HTMLParser
from http.client import HTTPSConnection
from urllib.parse import SplitResult, urljoin, urlsplit


SHORT_HOSTS = {"xhslink.com", "www.xhslink.com"}
POST_HOSTS = {"xiaohongshu.com", "www.xiaohongshu.com", "rednote.com", "www.rednote.com"}
POST_PATH = re.compile(r"/(?:explore|discovery/item)/([0-9a-fA-F]{24})/?")
# RedNote publishes the Open Graph video on the mobile share page.
MOBILE_AGENT = (
    "Mozilla/5.0 (iPhone; CPU iPhone OS 17_4 like Mac OS X) AppleWebKit/605.1.15 "
    "(KHTML, like Gecko) Version/17.4 Mobile/15E148 Safari/604.1"
)


def post_url(url: str) -> str | None:
    if not re.match(r"^https?://", url, re.I):
        url = "https://" + url
    try:
        parts = urlsplit(url)
    except ValueError:
        return None
    host = parts.netloc.lower()
    if host in SHORT_HOSTS:
        if not re.fullmatch(r"/(?:[a-zA-Z]/)?[a-zA-Z0-9_-]{3,64}/?", parts.path):
            return None
    elif host not in POST_HOSTS or not POST_PATH.fullmatch(parts.path):
        return None
    return parts._replace(scheme="https", netloc=host, fragment="").geturl()


class _PostMetadata(HTMLParser):
    def __init__(self):
        super().__init__()
        self.properties = {}

    def handle_starttag(self, tag, attrs):
        if tag == "meta":
            fields = dict(attrs)
            name = fields.get("property")
            if name in ("og:url", "og:video", "og:type"):
                self.properties.setdefault(name, fields.get("content") or "")


def resolve_video(url: str) -> SplitResult | None:
    post_id = None
    for _ in range(5):
        # Check every hop, including the change from Xiaohongshu to RedNote.
        url = post_url(url)
        if not url:
            return None
        parts = urlsplit(url)
        match = POST_PATH.fullmatch(parts.path)
        if post_id and (not match or match[1] != post_id):
            return None
        if match:
            post_id = match[1]
        conn = HTTPSConnection(parts.hostname, timeout=15)
        try:
            path = parts.path + ("?" + parts.query if parts.query else "")
            conn.request("GET", path, headers={"User-Agent": MOBILE_AGENT})
            response = conn.getresponse()
            if response.status in (301, 302, 303, 307, 308):
                location = response.getheader("Location")
                if not location:
                    return None
                url = urljoin(url, location)
                continue
            if response.status != 200 or not post_id:
                return None
            parser = _PostMetadata()
            parser.feed(response.read(1024 * 1024).decode("utf-8", errors="replace"))
        finally:
            conn.close()

        meta = parser.properties
        if meta.get("og:type", "video") != "video":
            return None
        canonical = post_url(meta.get("og:url", ""))
        canonical_post = canonical and POST_PATH.fullmatch(urlsplit(canonical).path)
        if not canonical_post or canonical_post[1] != post_id:
            return None
        media = urlsplit(meta.get("og:video", ""))
        if media.scheme not in ("http", "https") or not re.fullmatch(
            r"[a-z0-9-]+\.(?:rednotecdn|xhscdn)\.com", media.netloc, re.I
        ):
            return None
        return media._replace(scheme="https", fragment="")
    return None
