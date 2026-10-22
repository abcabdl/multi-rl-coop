from __future__ import annotations

import http.client
import io
import json
import os
import threading
import unittest
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

from partners.api_partner import APIConfig, APIPartner


class Response(io.BytesIO):
    status = 200


def completion(content='{"say":"","action":{"type":"wait"}}', **overrides):
    result = {"model": "returned-model", "id": "response-1", "usage": {"total_tokens": 8},
              "choices": [{"message": {"content": content}, "finish_reason": "stop"}]}
    result.update(overrides)
    return result


class APITests(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict(os.environ, {"TEST_API_KEY": "test-secret"})
        self.env.start()
        self.addCleanup(self.env.stop)
        self.partner = APIPartner(APIConfig("https://example.invalid/v1", "requested-model",
                                            api_key_env="TEST_API_KEY"))
        self.messages = [{"role": "user", "content": "test"}]

    def call(self, data):
        with patch.object(self.partner._opener, "open", return_value=Response(json.dumps(data).encode())):
            return self.partner.respond(self.messages)

    def test_config_validation(self):
        for url in ["ftp://example.invalid", "https://user:pass@example.invalid",
                    "https://example.invalid?key=secret", "https://example.invalid#key",
                    "https://", "http://example.invalid"]:
            with self.subTest(url=url), self.assertRaises(ValueError):
                APIConfig(url, "model")
        for kwargs in [{"temperature": float("nan")}, {"temperature": 3}, {"max_tokens": 0},
                       {"max_tokens": True}, {"timeout": 0}, {"timeout": float("inf")}]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                APIConfig("https://example.invalid", "model", **kwargs)

    def test_loopback_or_explicit_http(self):
        APIConfig("http://127.0.0.1:8000/v1", "model")
        APIConfig("http://example.invalid/v1", "model", allow_insecure_http=True)

    def test_missing_key_does_not_send_request(self):
        with patch.dict(os.environ, {}, clear=True), patch.object(self.partner._opener, "open") as send:
            response = self.partner.respond(self.messages)
        self.assertEqual(response.status, "configuration_error")
        self.assertIsNone(response.content)
        send.assert_not_called()

    def test_request_and_metadata(self):
        with patch.object(self.partner._opener, "open", return_value=Response(json.dumps(completion()).encode())) as send:
            response = self.partner.respond(self.messages)
        request = send.call_args.args[0]
        self.assertEqual(request.full_url, "https://example.invalid/v1/chat/completions")
        self.assertEqual(request.get_header("Authorization"), "Bearer test-secret")
        body = json.loads(request.data)
        self.assertEqual(body["model"], "requested-model")
        self.assertEqual(body["messages"], self.messages)
        self.assertNotIn("response_format", body)
        self.assertFalse(body["stream"])
        self.assertEqual(response.status, "ok")
        self.assertEqual(response.requested_model, "requested-model")
        self.assertEqual(response.returned_model, "returned-model")
        self.assertEqual(response.usage["total_tokens"], 8)
        self.assertNotIn("test-secret", json.dumps(response.to_dict()))
        send.assert_called_once()

    def test_transport_errors_are_not_decisions(self):
        for error in [TimeoutError(), urllib.error.URLError("test-secret"), OSError(),
                      http.client.IncompleteRead(b"test-secret")]:
            with patch.object(self.partner._opener, "open", side_effect=error) as send:
                response = self.partner.respond(self.messages)
            self.assertEqual(response.status, "transport_error")
            self.assertIsNone(response.content)
            self.assertNotIn("test-secret", json.dumps(response.to_dict()))
            send.assert_called_once()

    def test_http_error_redacts_body_and_does_not_retry(self):
        error = urllib.error.HTTPError("https://example.invalid", 429, "test-secret", {}, io.BytesIO(b"test-secret"))
        with patch.object(self.partner._opener, "open", side_effect=error) as send:
            response = self.partner.respond(self.messages)
        self.assertEqual(response.status, "http_error")
        self.assertEqual(response.http_status, 429)
        self.assertIsNone(response.content)
        self.assertNotIn("test-secret", json.dumps(response.to_dict()))
        send.assert_called_once()

    def test_non_json_success_is_response_error(self):
        with patch.object(self.partner._opener, "open", return_value=Response(b"not JSON")):
            response = self.partner.respond(self.messages)
        self.assertEqual(response.status, "response_error")
        self.assertEqual(response.http_status, 200)

    def test_bad_response_schemas(self):
        for data in [[], {}, {"choices": []}, {"choices": [None]},
                     {"choices": [{"message": {}}]},
                     completion(content=[{"text": "wait"}]),
                     completion(usage="eight")]:
            with self.subTest(data=data):
                self.assertEqual(self.call(data).status, "response_error")

    def test_empty_content_preserves_reasoning_without_using_it(self):
        data = completion(content="")
        data["choices"][0]["message"]["reasoning_content"] = '{"action":{"type":"give"}}'
        response = self.call(data)
        self.assertEqual(response.status, "ok")
        self.assertEqual(response.content, "")
        self.assertIn('"give"', response.reasoning_content)

    def test_truncation_and_null_are_preserved(self):
        data = completion(content=None)
        data["choices"][0]["finish_reason"] = "length"
        response = self.call(data)
        self.assertIsNone(response.content)
        self.assertEqual(response.finish_reason, "length")

    def test_invalid_content_is_not_repaired(self):
        response = self.call(completion(content="I pick give."))
        self.assertEqual(response.status, "ok")
        self.assertEqual(response.content, "I pick give.")

    def test_http_integration_and_redirect_refusal(self):
        requests = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                requests.append((self.path, self.headers.get("Authorization")))
                self.rfile.read(int(self.headers.get("Content-Length", "0")))
                if self.path.startswith("/redirect"):
                    self.send_response(307)
                    self.send_header("Location", "/v1/chat/completions")
                    self.end_headers()
                else:
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(json.dumps(completion()).encode())

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}"
            partner = APIPartner(APIConfig(url + "/v1", "model", api_key_env="TEST_API_KEY"))
            self.assertEqual(partner.respond(self.messages).status, "ok")
            redirected = APIPartner(APIConfig(url + "/redirect", "model", api_key_env="TEST_API_KEY"))
            response = redirected.respond(self.messages)
            self.assertEqual(response.status, "http_error")
            self.assertEqual(response.http_status, 307)
            self.assertEqual(len(requests), 2)
            self.assertEqual(requests[0], ("/v1/chat/completions", "Bearer test-secret"))
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
