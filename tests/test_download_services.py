import json
import unittest
from email.message import Message
from html.parser import HTMLParser
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch
from urllib.parse import quote, urlsplit

from yt_dlp import YoutubeDL

import app as media_app


NEW_SITE_URLS = {
    "reddit": ("https://www.reddit.com/r/videos/comments/example/", "https://v.redd.it/example"),
    "facebook": ("https://www.facebook.com/reel/123", "https://fb.watch/example/"),
    "twitch": ("https://www.twitch.tv/videos/123", "https://clips.twitch.tv/Example"),
    "vimeo": ("https://vimeo.com/123", "https://player.vimeo.com/video/123"),
    "bluesky": ("https://bsky.app/profile/example.test/post/example",),
    "dailymotion": ("https://www.dailymotion.com/video/example", "https://dai.ly/example"),
    "pinterest": ("https://www.pinterest.com/pin/123/", "https://www.pinterest.co.uk/pin/123/", "https://pin.it/example"),
    "streamable": ("https://streamable.com/example",),
}


class SupportedSitesParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.in_panel = False
        self.in_site = False
        self.sites = []
        self.site_attributes = []
        self.site_icons = []
        self.url_attributes = {}

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "section" and attrs.get("class") == "supported-sites":
            self.in_panel = True
        if self.in_panel and tag == "li":
            self.in_site = True
            self.site_attributes.append(attrs)
        if self.in_site and tag == "span" and "supported-site-icon" in attrs.get("class", ""):
            self.site_icons.append(attrs)
        if tag == "input" and attrs.get("id") == "youtube-url":
            self.url_attributes = attrs

    def handle_endtag(self, tag):
        if tag == "section":
            self.in_panel = False
        if tag == "li":
            self.in_site = False

    def handle_data(self, data):
        if self.in_site and data.strip():
            self.sites.append(data.strip())


class ImmediateThread:
    def __init__(self, target, daemon=None):
        self.target = target

    def start(self):
        self.target()


class DownloadServicesTest(unittest.TestCase):
    @patch("app.threading.Thread")
    def test_rednote_rejects_non_video_paths_before_starting_a_job(self, thread):
        client = media_app.app.test_client()
        for url in ("https://xhslink.com/", "https://xhslink.com.evil.test/o/abc",
                    "https://www.rednote.com/user/profile/123", "https://xiaohongshu.com/explore/",
                    "https://other.rednote.com/explore/1234567890abcdef12345678"):
            with self.subTest(url=url):
                self.assertEqual(client.post("/media/download", json={"url": url}).status_code, 400)
        thread.assert_not_called()

    @patch("app.DOUYIN_HOST", "")
    @patch("app._ffmpeg_available", return_value=True)
    @patch("app.threading.Thread", ImmediateThread)
    @patch("app.rednote.resolve_video", return_value=None)
    def test_unavailable_rednote_post_does_not_log_share_parameters(self, resolve, _ffmpeg):
        client = media_app.app.test_client()
        link = "http://xhslink.com/o/Example?xsec_token=not-for-logs"
        with self.assertLogs("media_converter") as messages:
            started = client.post("/media/download", json={"url": link}).get_json()
        job = media_app._youtube_jobs.pop(started["job_id"])
        resolve.assert_called_once_with(link.replace("http:", "https:"))
        self.assertEqual(job["status"], "error")
        self.assertEqual(job["service"], "rednote")
        self.assertIn("full RedNote share link", job["error"])
        self.assertNotIn("not-for-logs", str(messages.output))

    @patch("app.rednote.resolve_video")
    @patch("app.HTTPSConnection")
    def test_rednote_restarts_a_partial_transfer_with_a_fresh_media_link(self, connect, resolve):
        resolve.side_effect = [urlsplit(f"https://sns-v11.rednotecdn.com/video?v={n}") for n in (1, 2)]
        response = connect.return_value.getresponse.return_value
        response.status = 200
        response.headers = Message()
        response.headers["Content-Type"] = "video/mp4"
        video = b"\x00\x00\x00\x18ftypmp42"
        response.length = len(video)
        response.read.side_effect = [video[:-1], b"", video, b""]
        job = {"status": "downloading", "service_label": "RedNote", "service": "rednote"}
        with TemporaryDirectory() as folder:
            destination = Path(folder) / "test.part"
            media_app._fetch_public_video("https://xhslink.com/o/Example", destination, job)
            self.assertEqual(destination.read_bytes(), video)
        self.assertEqual([c.args for c in connect.return_value.request.call_args_list],
                         [("GET", "/video?v=1"), ("GET", "/video?v=2")])

    @patch("app.DOUYIN_HOST", "douyin")
    @patch("app._ffmpeg_available", return_value=True)
    @patch("app.threading.Thread")
    def test_douyin_only_accepts_video_and_share_paths(self, thread, _ffmpeg):
        client = media_app.app.test_client()
        for url in ("https://douyin.com/", "v.douyin.com/bad/path", "https://x.douyin.com/video/123",
                    "https://v.douyin.com.fake.example/code/", "https://douyin.com/user/123"):
            with self.subTest(url=url):
                self.assertEqual(client.post("/media/download", json={"url": url}).status_code, 400)
        thread.assert_not_called()

    @patch("app.DOUYIN_HOST", "douyin")
    @patch("app._ffmpeg_available", return_value=True)
    @patch("app.threading.Thread")
    @patch("app.HTTPConnection")
    def test_douyin_wait_and_bounded_feed_retry_are_reported(self, http, thread, _ffmpeg):
        client = media_app.app.test_client()
        started = client.post("/media/download", json={"url": "https://v.douyin.com/a-Bc123_/"}).get_json()
        job_id = started["job_id"]
        self.addCleanup(media_app._youtube_jobs.pop, job_id, None)
        self.assertIn("Opening the Douyin video", started["status_message"])
        stages = []

        def redirect():
            stages.append(client.get(f"/media/progress/{job_id}").get_json())
            return MagicMock(status=409)

        http.return_value.getresponse.side_effect = redirect
        with self.assertLogs("media_converter", level="WARNING"):
            thread.call_args.kwargs["target"]()
        self.assertEqual(len(stages), 2)
        self.assertIn("elapsed_seconds", stages[0])
        self.assertIn("Trying again", stages[1]["status_message"])
        failed = client.get(f"/media/progress/{job_id}").get_json()
        self.assertEqual(failed["status"], "error")
        self.assertIn("feed", failed["error"])
        self.assertNotIn("status_message", failed)

    @patch("app.DOUYIN_HOST", "douyin")
    @patch("app._ffmpeg_available", return_value=True)
    @patch("app.threading.Thread", ImmediateThread)
    @patch("app.HTTPConnection")
    @patch("app.subprocess.Popen")
    def test_douyin_jobs_send_only_the_code_and_clean_up(self, popen, http, _ffmpeg):
        client = media_app.app.test_client()
        response = http.return_value.getresponse.return_value
        response.status = 200
        response.headers = Message()
        response.headers["Content-Type"] = "video/mp4"
        data = b"\x00\x00\x00\x18ftypmp42"
        response.length = len(data)

        def convert(cmd, **kwargs):
            self.assertEqual(Path(cmd[cmd.index("-i") + 1]).read_bytes(), data)
            Path(cmd[-1]).write_bytes(b"output")
            return MagicMock(stdout=[], returncode=0)

        popen.side_effect = convert
        post_id = "1234567890123456789"
        cases = (
            ("https://v.douyin.com/a-Bc123_/?tracking=discard", "/share/a-Bc123_", "video", "mp4"),
            (f"www.douyin.com/video/{post_id}", f"/video/{post_id}", "audio", "mp3"),
            (f"https://www.iesdouyin.com/share/video/{post_id}/", f"/video/{post_id}", "audio", "aac"),
        )
        with TemporaryDirectory() as folder, patch.dict(
            media_app.SUPPORTED_DOWNLOAD_SERVICES["douyin"], folder=Path(folder)
        ):
            for url, path, mode, ext in cases:
                with self.subTest(url=url), self.assertLogs("media_converter"):
                    response.read.side_effect = [data, b""]
                    result = client.post("/media/download", json={
                        "url": url, "mode": mode, "audio_format": ext,
                    })
                    job = media_app._youtube_jobs.pop(result.get_json()["job_id"])
                    http.return_value.request.assert_called_with("GET", path)
                    self.assertEqual(job["status"], "complete")
                    self.assertEqual(job["service"], "douyin")
                    self.assertTrue(job["output_name"].endswith("." + ext))
            response.read.side_effect = [data[:-1], b"", data, b""]
            result = client.post("/media/download", json={"url": cases[0][0]})
            job = media_app._youtube_jobs.pop(result.get_json()["job_id"])
            self.assertEqual(job["status"], "complete")
            response.read.side_effect = [data[:-1], b"", data[:-1], b""]
            result = client.post("/media/download", json={"url": cases[0][0]})
            job = media_app._youtube_jobs.pop(result.get_json()["job_id"])
            self.assertEqual(job["status"], "error")
            self.assertIn("stopped before", job["error"])
            self.assertEqual(popen.call_count, 4)
            self.assertEqual(http.call_count, 7)
            self.assertFalse(list(Path(folder).glob("*.part")))

    @patch("app.DOUYIN_HOST", "")
    @patch("app._detect_gpu_encoder", return_value={})
    def test_douyin_hidden_without_helper(self, _gpu):
        client = media_app.app.test_client()
        self.assertNotIn('data-site="douyin"', client.get("/").get_data(as_text=True))
        self.assertEqual(client.post("/media/download", json={
            "url": "https://v.douyin.com/example/",
        }).status_code, 503)

    def test_new_sites_and_share_links_are_recognised(self):
        for service, urls in NEW_SITE_URLS.items():
            for url in urls:
                with self.subTest(url=url):
                    self.assertEqual(media_app._detect_download_service(url), service)

    def test_lookalike_domains_are_not_accepted(self):
        for domain in ("reddit.com.evil.test", "notfacebook.com", "twitch.tv@evil.test"):
            with self.subTest(domain=domain):
                self.assertIsNone(media_app._detect_download_service(f"https://{domain}/video"))

    @patch("app.threading.Thread")
    def test_x_home_pages_are_rejected_before_starting_a_job(self, thread):
        client = media_app.app.test_client()
        existing_jobs = set(media_app._youtube_jobs)
        urls = (
            "https://x.com/home",
            "https://x.com/home/?lang=en",
            "x.com/home#feed",
            "https://x.com?lang=en",
            "https://twitter.com/",
            "https://www.twitter.com/HOME",
            "https://mobile.twitter.com?lang=en",
        )
        for endpoint in ("/media/download", "/youtube/download"):
            for url in urls:
                with self.subTest(endpoint=endpoint, url=url):
                    response = client.post(endpoint, json={"url": url})
                    self.assertEqual(response.status_code, 400)
                    self.assertEqual(
                        response.get_json()["error"],
                        "Paste a link to a specific X/Twitter post containing video or audio, "
                        "rather than the home page.",
                    )
        self.assertEqual(set(media_app._youtube_jobs), existing_jobs)
        thread.assert_not_called()

    @patch("app._ytdlp_available", return_value=True)
    @patch("app.threading.Thread", ImmediateThread)
    @patch("app.subprocess.Popen")
    def test_x_post_and_other_media_paths_still_start_jobs(self, popen, _available):
        process = MagicMock()
        process.stdout = []
        process.returncode = 1
        popen.return_value = process
        client = media_app.app.test_client()
        urls = (
            "https://x.com/example/status/123",
            "https://twitter.com/example/status/123",
            "https://x.com/home/status/123",
            "https://x.com/i/broadcasts/123",
        )
        for url in urls:
            with self.subTest(url=url), self.assertLogs("media_converter"):
                response = client.post("/media/download", json={"url": url})
                self.assertEqual(response.status_code, 200)
                job_id = response.get_json()["job_id"]
                self.addCleanup(media_app._youtube_jobs.pop, job_id, None)
                self.assertEqual(media_app._youtube_jobs[job_id]["service"], "twitter")
                self.assertEqual(popen.call_args.args[0][-1], url)

    @patch("app._ytdlp_available", return_value=True)
    @patch("app.threading.Thread", ImmediateThread)
    @patch("app.subprocess.Popen")
    def test_video_quality_beats_codec_preference_within_cap(self, popen, _available):
        popen.return_value.stdout = []
        popen.return_value.returncode = 1
        client = media_app.app.test_client()
        for quality, expected in (("1080", 1080), ("720", 720), ("480", 360), ("best", 1440)):
            with self.subTest(quality=quality), self.assertLogs("media_converter"):
                response = client.post("/media/download", json={
                    "url": "https://www.youtube.com/watch?v=example", "quality": quality,
                })
                self.addCleanup(media_app._youtube_jobs.pop, response.get_json()["job_id"])
                cmd = popen.call_args.args[0]
                with YoutubeDL({"format": cmd[cmd.index("-f") + 1], "quiet": True,
                                "format_sort": cmd[cmd.index("-S") + 1].split(",")}) as ydl:
                    result = ydl.process_ie_result({
                        "id": "example", "title": "example", "extractor": "test",
                        "formats": [
                            {"format_id": name, "url": f"https://example.test/{name}.mp4",
                             "height": h, "vcodec": vc, "acodec": ac}
                            for name, h, vc, ac in (
                                ("muxed", 360, "avc1", "mp4a.40.2"),
                                ("hd", 720, "avc1", "none"), ("fullhd", 1080, "avc1", "none"),
                                ("qhd", 1440, "vp9", "none"), ("audio", None, "none", "mp4a.40.2"),
                            )
                        ],
                    }, download=False)
                self.assertEqual(result["height"], expected)

    @patch("app._spotdl_available", return_value=True)
    @patch("app._ytdlp_available", return_value=True)
    @patch("app.subprocess.Popen")
    def test_flac_audio_downloads_are_rejected(self, popen, _ytdlp, _spotdl):
        client = media_app.app.test_client()

        for url in (
            "https://www.youtube.com/watch?v=example",
            "https://open.spotify.com/track/example",
        ):
            with self.subTest(url=url):
                response = client.post(
                    "/media/download",
                    json={"url": url, "mode": "audio", "audio_format": "flac"},
                )
                self.assertEqual(response.status_code, 400)
                self.assertEqual(
                    response.get_json()["error"],
                    "Unsupported audio format. Use mp3 or aac.",
                )
        popen.assert_not_called()

    @patch("app._ytdlp_available", return_value=True)
    @patch("app.threading.Thread", ImmediateThread)
    @patch("app.subprocess.Popen")
    def test_new_sites_start_jobs_in_their_own_folders(self, popen, _available):
        process = MagicMock()
        process.stdout = []
        process.returncode = 1
        popen.return_value = process
        client = media_app.app.test_client()
        for service, urls in NEW_SITE_URLS.items():
            for mode in ("video", "audio"):
                with self.subTest(service=service, mode=mode):
                    with self.assertLogs("media_converter"):
                        response = client.post("/media/download", json={"url": urls[0], "mode": mode})
                    self.assertEqual(response.status_code, 200)
                    job_id = response.get_json()["job_id"]
                    try:
                        job = media_app._youtube_jobs[job_id]
                        self.assertEqual(job["service"], service)
                        self.assertEqual(job["mode"], mode)
                        command = popen.call_args.args[0]
                        self.assertEqual(command[-1], urls[0])
                        self.assertEqual(
                            command[command.index("-o") + 1],
                            str(media_app.DOWNLOADS_FOLDER / service / f"{job_id}.%(ext)s"),
                        )
                    finally:
                        media_app._youtube_jobs.pop(job_id, None)

    def test_audio_tag_rules_name_songs_from_music_data_or_titles(self):
        import yt_dlp

        opts = yt_dlp.parse_options(media_app.YTDLP_AUDIO_TAG_ARGS).ydl_opts
        cases = (
            ({"title": "Rick Astley - Never Gonna Give You Up (Official Video) (4K Remaster)",
              "uploader": "Rick Astley"}, "Rick Astley", "Never Gonna Give You Up"),
            ({"title": "Song - Remastered 2011", "track": "Song - Remastered 2011",
              "artist": "Band", "uploader": "Band - Topic"}, "Band", "Song - Remastered 2011"),
            ({"title": "Rainy Day Beats [Lyric Video]", "uploader": "Chill Corner - Topic"},
             "Chill Corner", "Rainy Day Beats"),
        )
        with YoutubeDL({**opts, "quiet": True}) as ydl:
            for info, artist, title in cases:
                with self.subTest(title=info["title"]):
                    result, _ = ydl.pre_process({"id": "x", "extractor": "test", **info})
                    self.assertEqual((result["meta_artist"], result["meta_title"]), (artist, title))

    @patch("app._ytdlp_available", return_value=True)
    @patch("app.threading.Thread", ImmediateThread)
    @patch("app.subprocess.Popen")
    def test_downloads_are_served_under_their_title(self, popen, _available):
        client = media_app.app.test_client()
        cases = (
            ("audio", "mp3", {"meta_artist": "Rick Astley", "meta_title": "Never Gonna Give You Up",
                              "title": "ignored"}, "Rick Astley - Never Gonna Give You Up.mp3"),
            ("video", "mp4", {"title": 'AC/DC: "Live" <1991>'}, "AC_DC_ _Live_ _1991.mp4"),
            ("audio", "mp3", {"meta_artist": "宇多田ヒカル", "meta_title": "First Love"},
             "宇多田ヒカル - First Love.mp3"),
            ("audio", "mp3", {}, None),
        )
        with TemporaryDirectory() as folder, patch.dict(
            media_app.SUPPORTED_DOWNLOAD_SERVICES["youtube"], folder=Path(folder)
        ):
            for mode, ext, printed, expected in cases:
                def run(cmd, **kwargs):
                    Path(cmd[cmd.index("-o") + 1].replace("%(ext)s", ext)).write_bytes(b"media")
                    if printed:
                        name_file = Path(cmd[cmd.index("--print-to-file") + 2])
                        name_file.write_text(json.dumps(printed) + "\n", encoding="utf-8")
                    return MagicMock(stdout=[], returncode=0)

                popen.side_effect = run
                with self.subTest(mode=mode, expected=expected), self.assertLogs("media_converter"):
                    job_id = client.post("/media/download", json={
                        "url": "https://music.youtube.com/watch?v=example", "mode": mode,
                    }).get_json()["job_id"]
                    self.addCleanup(media_app._youtube_jobs.pop, job_id, None)
                    self.assertEqual("--embed-metadata" in popen.call_args.args[0], mode == "audio")
                    expected = expected or f"{job_id}.{ext}"
                    progress = client.get(f"/media/progress/{job_id}").get_json()
                    self.assertEqual(progress["download_name"], expected)
                    response = client.get(f"/media/file/{job_id}")
                    disposition = response.headers["Content-Disposition"]
                    self.assertTrue(expected in disposition or quote(expected) in disposition, disposition)
                    response.close()
                    self.assertEqual([p.name for p in Path(folder).iterdir()], [f"{job_id}.{ext}"])
                    Path(folder, f"{job_id}.{ext}").unlink()

    def test_download_names_are_safe_filenames(self):
        self.assertEqual(media_app._safe_download_name(" ..CON. ", ".mp3"), "_CON.mp3")
        self.assertIsNone(media_app._safe_download_name(" ?. ", ".mp3"))
        self.assertEqual(len(media_app._safe_download_name("a" * 300, ".mp3")), 154)
        self.assertEqual(media_app._song_label("Rick Astley", "Rick Astley - Live"), "Rick Astley - Live")

    @patch("app.DOUYIN_HOST", "douyin")
    @patch("app._detect_gpu_encoder", return_value={})
    def test_supported_sites_panel_in_full_and_downloader_only_modes(self, _gpu):
        client = media_app.app.test_client()
        for converter_enabled in (True, False):
            with self.subTest(converter_enabled=converter_enabled), patch.object(
                media_app, "ENABLE_CONVERTER", converter_enabled
            ):
                response = client.get("/")
                parser = SupportedSitesParser()
                parser.feed(response.get_data(as_text=True))
                self.assertEqual(
                    parser.sites,
                    ["YouTube", "Instagram", "TikTok", "Douyin", "RedNote", "X/Twitter", "Reddit", "Facebook",
                     "Twitch", "Vimeo", "Bluesky", "Dailymotion", "Pinterest", "Streamable", "Spotify"],
                )
                self.assertNotIn("PornHub", parser.sites)
                self.assertEqual(
                    [attrs["title"] for attrs in parser.site_attributes],
                    parser.sites,
                )
                self.assertEqual(len(parser.site_icons), len(parser.sites))
                self.assertTrue(all(attrs.get("aria-hidden") == "true" for attrs in parser.site_icons))
                for attrs in parser.site_icons:
                    icon_response = client.get(
                        f"/static/site-icons/{attrs['data-site']}.svg"
                    )
                    self.assertEqual(icon_response.status_code, 200)
                    self.assertIn("<svg", icon_response.get_data(as_text=True))
                    icon_response.close()
                self.assertEqual(parser.url_attributes["placeholder"], "Paste a video or audio URL")
                self.assertEqual(
                    set(parser.url_attributes["aria-describedby"].split()),
                    {"supported-sites-note"},
                )
                page = response.get_data(as_text=True)
                self.assertNotIn('<option value="flac">', page)
                self.assertIn('href="https://github.com/M1XZG/media-converter"', page)
                self.assertRegex(
                    page,
                    r'(?s)<div class="footer-copy">.*?</div>\s*'
                    r'<div class="footer-repo">\s*<a class="footer-repo-link"',
                )
                github_icon_response = client.get("/static/site-icons/github.svg")
                self.assertEqual(github_icon_response.status_code, 200)
                github_icon_response.close()
                self.assertNotIn("saved permanently", response.get_data(as_text=True))
                response.close()


if __name__ == "__main__":
    unittest.main()
