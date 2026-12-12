import importlib.util
import unittest
from unittest.mock import MagicMock, patch


@unittest.skipUnless(importlib.util.find_spec("playwright"), "Install douyin/requirements.txt for helper tests")
class DouyinHelperTest(unittest.TestCase):
    def setUp(self):
        from douyin import server

        self.server = server
        self.client = server.app.test_client()

    @patch("douyin.server.player_sources")
    @patch("douyin.server.HTTPSConnection")
    def test_only_post_ids_from_official_redirects_reach_the_player(self, conn, player):
        response = conn.return_value.getresponse.return_value
        response.status = 302
        player.return_value = []
        post_id = "1234567890123456789"
        for location in (f"https://www.douyin.com.evil.test/video/{post_id}",
                         f"https://www.douyin.com/jingxuan?modal_id={post_id}"):
            response.getheader.return_value = location
            self.assertEqual(self.client.get("/share/example").status_code, 422)
        player.assert_not_called()
        response.getheader.return_value = f"https://www.iesdouyin.com/share/video/{post_id}/?from=share"
        self.assertEqual(self.client.get("/share/example").status_code, 422)
        player.assert_called_once_with(post_id)

    @patch("douyin.server.sync_playwright")
    def test_recommendation_feed_cannot_be_returned_as_requested_video(self, playwright):
        browser = playwright.return_value.__enter__.return_value.chromium.launch.return_value
        page = browser.new_context.return_value.new_page.return_value
        page.url = "https://www.douyin.com/jingxuan?modal_id=9876543210987654321"
        page.wait_for_function.return_value.json_value.return_value = []
        self.assertEqual(self.client.get("/video/1234567890123456789").status_code, 409)
        browser.close.assert_called_once()

    @patch("douyin.server.sync_playwright")
    def test_second_feed_redirect_retries_only_the_original_post(self, playwright):
        browser = playwright.return_value.__enter__.return_value.chromium.launch.return_value
        page = browser.new_context.return_value.new_page.return_value
        target = "https://www.douyin.com/video/1234567890123456789"
        feed = "https://www.douyin.com/jingxuan?modal_id=9876543210987654321"
        destinations = iter([feed, feed, target])

        def navigate(url, **kwargs):
            self.assertEqual(url, target)
            page.url = next(destinations)
            return MagicMock(ok=True)

        page.goto.side_effect = navigate
        page.wait_for_function.return_value.json_value.side_effect = [
            [], [], ["https://v1.zjcdn.com/requested.mp4"],
        ]
        self.assertEqual(self.server.player_sources("1234567890123456789"),
                         ["https://v1.zjcdn.com/requested.mp4"])

    def test_untrusted_media_sources_are_not_forwarded(self):
        page = MagicMock()
        page.wait_for_function.return_value.json_value.return_value = [
            "https://v1.zjcdn.com.evil.test/media", "http://v1.zjcdn.com/video",
            "https://example.com@v1.zjcdn.com/private", "https://v1.zjcdn.com/video",
        ]
        self.assertEqual(self.server.read_player(page, "https://www.douyin.com/video/1234567890123456789"),
                         ["https://v1.zjcdn.com/video"])
