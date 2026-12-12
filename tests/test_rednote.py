import unittest
from unittest.mock import MagicMock, patch

import rednote


class RedNoteTest(unittest.TestCase):
    short = "http://xhslink.com/o/AbC123"
    note = "1234567890abcdef12345678"
    post = f"https://www.rednote.com/discovery/item/{note}"

    @patch("rednote.HTTPSConnection")
    def test_follow_share_across_both_post_domains_and_preserve_query(self, connect):
        response = connect.return_value.getresponse.return_value
        response.status = 302
        page = MagicMock(status=200)
        page.read.return_value = (
            f'<meta property="og:url" content="{self.post}">'
            '<meta content="https://sns-v11.rednotecdn.com/example.mp4?a=1&amp;b=2" property="og:video">'
        ).encode()
        share = f"/discovery/item/{self.note}?xsec_token=example"
        response.getheader.side_effect = ["https://www.xiaohongshu.com" + share,
                                          "https://www.rednote.com" + share]
        connect.return_value.getresponse.side_effect = [response, response, page]
        media = rednote.resolve_video(self.short)
        self.assertEqual(media.geturl(), "https://sns-v11.rednotecdn.com/example.mp4?a=1&b=2")
        self.assertEqual([c.args[0] for c in connect.call_args_list],
                         ["xhslink.com", "www.xiaohongshu.com", "www.rednote.com"])
        self.assertEqual([c.args[1] for c in connect.return_value.request.call_args_list],
                         ["/o/AbC123", share, share])

    @patch("rednote.HTTPSConnection")
    def test_redirects_stop_at_unrelated_hosts_different_posts_or_loops(self, connect):
        response = connect.return_value.getresponse.return_value
        response.status = 302
        for other in ("https://www.rednote.com.example.org/explore/" + self.note,
                      "https://www.rednote.com/website-login/error",
                      self.post.replace(self.note, "a" * 24)):
            with self.subTest(other=other):
                connect.reset_mock()
                response.getheader.return_value = other
                self.assertIsNone(rednote.resolve_video(self.post))
                self.assertEqual(connect.call_count, 1)
        connect.reset_mock()
        response.getheader.return_value = self.short
        self.assertIsNone(rednote.resolve_video(self.short))
        self.assertLessEqual(connect.call_count, 5)

    @patch("rednote.HTTPSConnection")
    def test_direct_links_only_return_the_matching_public_video(self, connect):
        response = connect.return_value.getresponse.return_value
        response.status = 200
        media = '<meta property="og:video" content="https://sns-video.xhscdn.com/post.mp4">'
        video = media + f'<meta property="og:url" content="{self.post}">'
        url = f"www.xiaohongshu.com/explore/{self.note}"
        response.read.return_value = video.encode()
        self.assertEqual(rednote.resolve_video(url).hostname, "sns-video.xhscdn.com")
        for html in (media, '<meta property="og:type" content="article">',
                     video.replace("xhscdn.com/", "xhscdn.com.evil/"), video.replace(self.note, "b" * 24)):
            with self.subTest(html=html):
                response.read.return_value = html.encode()
                self.assertIsNone(rednote.resolve_video(url))
