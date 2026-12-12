"""Private, signed-out player for public Douyin video posts."""

import re
from http.client import HTTPSConnection, HTTPException
from threading import Lock
from time import monotonic
from urllib.parse import urlsplit

from flask import Flask, Response, abort
from playwright.sync_api import Error as BrowserError, TimeoutError as BrowserTimeout, sync_playwright

app = Flask(__name__)
browser_slot = Lock()
CDNS = ("zjcdn.com", "douyinvod.com")
PLAYER_DOMAINS = CDNS + (
    "douyin.com", "douyinstatic.com", "byteimg.com", "bytetos.com", "bytescm.com",
    "yhgfb-cn-static.com", "bytednsdoc.com", "bytegoofy.com", "bytedance.com",
    "zijieapi.com", "ibytedapm.com", "applogcdn.com", "zz.bdstatic.com",
)


def allowed(url, domains):
    try:
        parts = urlsplit(url)
        return (parts.scheme == "https" and parts.hostname == parts.netloc
                and any(parts.hostname == d or parts.hostname.endswith("." + d) for d in domains))
    except ValueError:
        return False


def video_id(kind, value):
    if kind == "video" and re.fullmatch(r"[0-9]{15,22}", value):
        return value
    if kind != "share" or not re.fullmatch(r"[a-zA-Z0-9_-]{3,64}", value):
        abort(400)

    # Follow only the post ID, never a redirect destination supplied by a share link.
    conn = HTTPSConnection("v.douyin.com", timeout=10)
    try:
        conn.request("GET", f"/{value}/")
        response = conn.getresponse()
        location = response.getheader("Location", "")
        if response.status not in (301, 302, 303, 307, 308):
            abort(422)
        match = re.fullmatch(
            r"https://(?:www\.)?(?:douyin\.com/video|iesdouyin\.com/share/video)/([0-9]{15,22})/?(?:[?#].*)?",
            location,
        )
        if not match:
            abort(422)
        return match[1]
    finally:
        conn.close()


def read_player(page, target, timeout=28000):
    # Ignore the loading animation. Read the URL and media in the same browser tick
    # so that autoplay cannot switch posts between checking the ID and reading src.
    result = page.wait_for_function("""({target, domains}) => {
        if (location.pathname === '/jingxuan') {
            return document.title && document.querySelector('video') ? [] : false;
        }
        if (location.origin + location.pathname !== target) return false;
        const video = document.querySelector('video');
        if (!video) return false;
        const urls = [video.currentSrc, ...Array.from(video.querySelectorAll('source'), s => s.src)];
        const sources = urls.filter(url => url && domains.some(d => new URL(url).hostname.endsWith('.' + d)));
        return sources.length ? sources : false;
    }""", arg={"target": target, "domains": CDNS}, timeout=timeout)
    return [url for url in dict.fromkeys(result.json_value()) if allowed(url, CDNS)]


def player_sources(post_id):
    target = f"https://www.douyin.com/video/{post_id}"
    with sync_playwright() as pw:
        browser = pw.chromium.launch(timeout=12000)
        try:
            context = browser.new_context(accept_downloads=False, service_workers="block")

            def restrict(route):
                req = route.request
                if req.resource_type in ("image", "font") or not allowed(req.url, PLAYER_DOMAINS):
                    route.abort()
                else:
                    route.continue_()

            context.route("**/*", restrict)
            page = context.new_page()
            # A first visit can land on the feed twice. Reserve time for the MP4 transfer.
            deadline = monotonic() + 65
            for _ in range(3):
                remaining = int((deadline - monotonic()) * 1000)
                if remaining <= 0:
                    break
                # The player can be ready before all the page scripts have loaded.
                response = page.goto(target, wait_until="commit", timeout=min(15000, remaining))
                if not response or not response.ok:
                    return []
                remaining = int((deadline - monotonic()) * 1000)
                if remaining <= 0:
                    break
                try:
                    urls = read_player(page, target, timeout=min(28000, remaining))
                except BrowserTimeout:
                    if urlsplit(page.url).path != "/jingxuan":
                        raise
                    urls = []
                if urlsplit(page.url).path != "/jingxuan":
                    return urls if page.url.split("?", 1)[0] == target else []
            # Only a confirmed feed redirect warrants a fresh attempt by the app.
            if urlsplit(page.url).path == "/jingxuan":
                abort(409)
            return []
        finally:
            browser.close()


def video_response(sources):
    for url in sources:
        parts = urlsplit(url)
        conn = HTTPSConnection(parts.hostname, timeout=45)
        try:
            conn.request("GET", parts.path + ("?" + parts.query if parts.query else ""))
            media = conn.getresponse()
            if media.status == 200 and media.headers.get_content_type() == "video/mp4" and media.length:
                break
        except (OSError, HTTPException):
            pass
        conn.close()
    else:
        app.logger.info("No playable public MP4 found")
        abort(422)

    def chunks():
        try:
            while chunk := media.read1(128 * 1024):
                yield chunk
        except (OSError, HTTPException) as exc:
            app.logger.warning("Media transfer interrupted: %s", type(exc).__name__)
        finally:
            conn.close()

    return Response(chunks(), mimetype="video/mp4", headers={"Content-Length": str(media.length)})


@app.get("/health")
def health():
    return "ok"


@app.get("/<kind>/<value>")
def download(kind, value):
    try:
        # One Chromium instance fits the container budget. Streaming doesn't need it.
        if not browser_slot.acquire(timeout=10):
            abort(503)
        try:
            sources = player_sources(video_id(kind, value))
        finally:
            browser_slot.release()
        return video_response(sources)
    except (BrowserError, HTTPException, OSError, ValueError) as exc:
        # Do not expose temporary media URLs or browser diagnostics to the client.
        app.logger.warning("Public playback failed: %s", type(exc).__name__)
        abort(502)
