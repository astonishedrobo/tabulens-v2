import json
from pathlib import Path
import tempfile
import unittest

import httpx

from tabulens.ocr_client import OCRAPIError, VLLMOCRClient


class VLLMOCRClientTests(unittest.TestCase):
    def test_health_and_multimodal_chat_request(self):
        observed = {}

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/health":
                return httpx.Response(200, text="ok")
            if request.url.path == "/v1/models":
                return httpx.Response(200, json={"data": [{"id": "baidu/Unlimited-OCR"}]})
            if request.url.path == "/v1/chat/completions":
                observed.update(json.loads(request.content))
                return httpx.Response(
                    200,
                    json={
                        "choices": [{"message": {"content": "<PAGE><table></table>"}}],
                        "usage": {"completion_tokens": 12},
                    },
                )
            return httpx.Response(404)

        transport = httpx.MockTransport(handler)
        http_client = httpx.Client(transport=transport)
        client = VLLMOCRClient(
            "http://localhost:8000",
            "baidu/Unlimited-OCR",
            client=http_client,
        )

        with tempfile.TemporaryDirectory() as directory:
            image = Path(directory) / "page.png"
            image.write_bytes(b"not-a-real-png")
            self.assertEqual(client.check_health()["status"], "ok")
            text, tokens = client.infer_multi([image], "parse", 128)

        self.assertEqual(text, "<PAGE><table></table>")
        self.assertEqual(tokens, 12)
        content = observed["messages"][0]["content"]
        self.assertEqual(content[0], {"type": "text", "text": "parse"})
        self.assertTrue(content[1]["image_url"]["url"].startswith("data:image/png;base64,"))

    def test_rejects_wrong_model(self):
        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/health":
                return httpx.Response(200)
            return httpx.Response(200, json={"data": [{"id": "different-model"}]})

        client = VLLMOCRClient(
            "http://localhost:8000/v1",
            "baidu/Unlimited-OCR",
            client=httpx.Client(transport=httpx.MockTransport(handler)),
        )
        with self.assertRaises(OCRAPIError):
            client.check_health()


if __name__ == "__main__":
    unittest.main()
