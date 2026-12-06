"""Tests for VLM client timeout vs unreachable handling, auth, and caption support."""
from __future__ import annotations

import io
import json
import unittest
import urllib.error
from unittest.mock import patch

from PIL import Image

from core import vlm_ocr

PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 32


class _FakeResponse:
    def __init__(self, payload: dict, status: int = 200):
        self._raw = json.dumps(payload).encode("utf-8")
        self.status = status

    def read(self) -> bytes:
        return self._raw

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False


class VlmClientTests(unittest.TestCase):
    def setUp(self):
        vlm_ocr.reset_vlm_health()

    def tearDown(self):
        vlm_ocr.reset_vlm_health()

    def test_timeout_does_not_blacklist_endpoint(self):
        calls = 0

        def fake_urlopen(_req, timeout=0):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise TimeoutError("timed out")
            return _FakeResponse({"message": {"content": "transcricao ok"}})

        with patch("core.vlm_ocr.urllib.request.urlopen", side_effect=fake_urlopen):
            first = vlm_ocr.parse_page_image(
                PNG, base_url="http://127.0.0.1:11434/v1", model="qwen3-vl:8b-instruct"
            )
            second = vlm_ocr.parse_page_image(
                PNG, base_url="http://127.0.0.1:11434/v1", model="qwen3-vl:8b-instruct"
            )

        self.assertIsNone(first)
        self.assertEqual(second, "transcricao ok")
        self.assertEqual(calls, 2)

    def test_connection_refused_marks_endpoint_unreachable(self):
        calls = 0

        def fake_urlopen(_req, timeout=0):
            nonlocal calls
            calls += 1
            raise urllib.error.URLError(ConnectionRefusedError("refused"))

        with patch("core.vlm_ocr.urllib.request.urlopen", side_effect=fake_urlopen):
            first = vlm_ocr.parse_page_image(
                PNG, base_url="http://127.0.0.1:19999/v1", model="qwen3-vl:8b-instruct"
            )
            second = vlm_ocr.parse_page_image(
                PNG, base_url="http://127.0.0.1:19999/v1", model="qwen3-vl:8b-instruct"
            )

        self.assertIsNone(first)
        self.assertIsNone(second)
        self.assertEqual(calls, 1)

    def test_vlm_available_sends_bearer_token_when_configured(self):
        seen_headers = {}

        def fake_urlopen(req, timeout=0):
            seen_headers.update(dict(req.header_items()))
            return _FakeResponse({"data": []}, status=200)

        with patch("core.vlm_ocr.urllib.request.urlopen", side_effect=fake_urlopen):
            ok = vlm_ocr.vlm_available(
                base_url="https://api.example.com/v1",
                model="custom-vl",
                api_key="secret-token",
            )

        self.assertTrue(ok)
        self.assertEqual(seen_headers.get("Authorization"), "Bearer secret-token")

    def test_supports_image_description_accepts_generic_openai_vlms(self):
        self.assertTrue(
            vlm_ocr.supports_image_description(
                base_url="http://127.0.0.1:8080/v1",
                model="llava-next-7b",
            )
        )
        self.assertFalse(
            vlm_ocr.supports_image_description(
                base_url="http://127.0.0.1:8000/v1",
                model="nvidia/NVIDIA-Nemotron-Parse-2.0",
            )
        )
        self.assertFalse(
            vlm_ocr.supports_image_description(
                base_url="http://127.0.0.1:8001/v1",
                model="PaddlePaddle/PaddleOCR-VL-1.6",
            )
        )

    def test_downscale_for_vlm_resizes_large_images_and_keeps_small_or_invalid(self):
        buf_big = io.BytesIO()
        Image.new("RGB", (2400, 3200), "white").save(buf_big, format="PNG")
        resized = vlm_ocr._downscale_for_vlm(buf_big.getvalue(), 1024)
        with Image.open(io.BytesIO(resized)) as img:
            self.assertLessEqual(max(img.size), 1024)

        buf_small = io.BytesIO()
        Image.new("RGB", (640, 480), "white").save(buf_small, format="PNG")
        small_bytes = buf_small.getvalue()
        self.assertEqual(vlm_ocr._downscale_for_vlm(small_bytes, 1024), small_bytes)
        self.assertEqual(vlm_ocr._downscale_for_vlm(PNG, 1024), PNG)

    def test_ollama_payloads_use_bounded_num_ctx_and_keep_alive(self):
        seen_payloads = []

        def fake_urlopen(req, timeout=0):
            seen_payloads.append(json.loads(req.data.decode("utf-8")))
            return _FakeResponse({"message": {"content": "ok"}})

        with patch("core.vlm_ocr.urllib.request.urlopen", side_effect=fake_urlopen):
            vlm_ocr.describe_image(
                PNG, base_url="http://127.0.0.1:11434/v1", model="qwen3-vl:8b-instruct"
            )
            vlm_ocr.parse_page_image(
                PNG, base_url="http://127.0.0.1:11434/v1", model="qwen3-vl:8b-instruct"
            )

        self.assertEqual(len(seen_payloads), 2)
        self.assertEqual(seen_payloads[0]["options"]["num_ctx"], 4096)
        self.assertEqual(seen_payloads[0]["options"]["num_predict"], 320)
        self.assertEqual(seen_payloads[0]["options"]["repeat_penalty"], 1.15)
        self.assertEqual(seen_payloads[0]["keep_alive"], "10m")
        self.assertEqual(seen_payloads[1]["options"]["num_ctx"], 8192)
        self.assertEqual(seen_payloads[1]["options"]["repeat_penalty"], 1.15)
        self.assertEqual(seen_payloads[1]["keep_alive"], "10m")

    def test_describe_image_returns_none_on_ignorar_sentinel(self):
        with patch(
            "core.vlm_ocr.urllib.request.urlopen",
            return_value=_FakeResponse({"message": {"content": "[IGNORAR]"}}),
        ):
            caption = vlm_ocr.describe_image(
                PNG, base_url="http://127.0.0.1:11434/v1", model="qwen3-vl:8b-instruct"
            )
        self.assertIsNone(caption)
        self.assertTrue(vlm_ocr.was_last_describe_ignored())

    def test_unload_ollama_model_sends_keep_alive_zero_and_swallows_errors(self):
        seen = []

        def fake_urlopen(req, timeout=0):
            seen.append((req.full_url, json.loads(req.data.decode("utf-8"))))
            return _FakeResponse({}, status=200)

        with patch("core.vlm_ocr.urllib.request.urlopen", side_effect=fake_urlopen):
            vlm_ocr.unload_ollama_model(
                base_url="http://127.0.0.1:11434/v1", model="qwen3-vl:8b-instruct"
            )
        self.assertEqual(len(seen), 1)
        self.assertTrue(seen[0][0].endswith("/api/chat"))
        self.assertEqual(seen[0][1]["keep_alive"], 0)

        with patch(
            "core.vlm_ocr.urllib.request.urlopen",
            side_effect=urllib.error.URLError(ConnectionRefusedError("down")),
        ):
            vlm_ocr.unload_ollama_model(
                base_url="http://127.0.0.1:11434/v1", model="qwen3-vl:8b-instruct"
            )

    def test_ollama_cuda_oom_retries_once_with_smaller_ctx(self):
        calls = []

        def fake_urlopen(req, timeout=0):
            payload = json.loads(req.data.decode("utf-8"))
            calls.append(payload)
            if len(calls) == 1:
                body = io.BytesIO(b'{"error":"cudaMalloc failed: out of memory"}')
                raise urllib.error.HTTPError(
                    req.full_url, 500, "Internal Server Error", {}, body
                )
            return _FakeResponse({"message": {"content": "foto descrita"}})

        with patch("core.vlm_ocr.urllib.request.urlopen", side_effect=fake_urlopen):
            text = vlm_ocr.describe_image(
                PNG, base_url="http://127.0.0.1:11434/v1", model="qwen3-vl:8b-instruct"
            )

        self.assertEqual(text, "foto descrita")
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0]["options"]["num_ctx"], 4096)
        self.assertEqual(calls[1]["options"]["num_ctx"], 2048)


if __name__ == "__main__":
    unittest.main()
