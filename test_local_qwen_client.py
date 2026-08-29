import unittest

from local_qwen_client import build_payload, parse_json_object


class LocalQwenClientTest(unittest.TestCase):
    def test_multimodal_payload(self):
        payload = build_payload("看到了什么？", [b"jpeg"])
        content = payload["messages"][0]["content"]
        self.assertEqual(content[0]["type"], "text")
        self.assertTrue(content[1]["image_url"]["url"].startswith("data:image/jpeg;base64,"))

    def test_json_fence(self):
        self.assertEqual(parse_json_object("```json\n{\"a\": 1}\n```"), {"a": 1})


if __name__ == "__main__":
    unittest.main()
