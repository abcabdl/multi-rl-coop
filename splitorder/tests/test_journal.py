from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from eval.journal import JsonlWriter
from eval.probe_api import probe
from partners.api_partner import APIReply


class JournalTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "run.jsonl"

    def test_records_are_readable_before_close(self):
        with JsonlWriter(self.path) as writer:
            writer.write("step", {"raw_output": "a\nb", "delta": [0, -0.5]})
            writer.write("end", {"status": "transport_error", "score": None})
            lines = self.path.read_text().splitlines()
            self.assertEqual(len(lines), 2)
            rows = [json.loads(line) for line in lines]
            self.assertEqual(rows[0]["raw_output"], "a\nb")
            self.assertEqual([row["record_index"] for row in rows], [0, 1])
            self.assertIsNone(rows[1]["score"])

    def test_existing_output_is_not_overwritten(self):
        self.path.write_text("existing")
        with self.assertRaises(FileExistsError):
            JsonlWriter(self.path)
        self.assertEqual(self.path.read_text(), "existing")

    def test_rejects_nonfinite_and_reserved_metadata(self):
        with JsonlWriter(self.path) as writer:
            for fields in [{"value": float("nan")}, {"event": "pretend"}, {"record_index": 9}]:
                with self.assertRaises(ValueError):
                    writer.write("step", fields)
            writer.write("end", {"ok": True})
        self.assertEqual(json.loads(self.path.read_text())["record_index"], 0)

    def test_preserves_partial_run_on_exception(self):
        with self.assertRaises(RuntimeError):
            with JsonlWriter(self.path) as writer:
                writer.write("start", {"id": 1})
                raise RuntimeError("interrupted")
        self.assertEqual(json.loads(self.path.read_text())["event"], "start")

    def test_probe_logs_transport_failure_without_parse_or_score(self):
        failure = APIReply("transport_error", None, None, "mock", None, None,
                           None, None, None, "TimeoutError", 0.1)
        with patch("eval.probe_api.APIPartner.respond", return_value=failure):
            code = probe("https://example.invalid/v1", ["mock"], self.path)
        self.assertEqual(code, 1)
        row = json.loads(self.path.read_text())
        self.assertIsNone(row["parse"])
        self.assertNotIn("score", row)
        self.assertEqual(row["purpose"], "transport_only_not_qualification")

    def test_probe_keeps_invalid_answer_and_returns_failure(self):
        response = APIReply("ok", "not json", None, "mock", "mock", "stop",
                            {}, "id", 200, None, 0.1)
        with patch("eval.probe_api.APIPartner.respond", return_value=response):
            code = probe("https://example.invalid/v1", ["mock"], self.path)
        row = json.loads(self.path.read_text())
        self.assertEqual(code, 1)
        self.assertEqual(row["response"]["content"], "not json")
        self.assertFalse(row["parse"]["valid"])

    def test_probe_accepts_exact_requested_action(self):
        response = APIReply("ok", '{"say":"","request":null,"action":{"type":"wait","item":null}}', None,
                            "mock", "mock", "stop", {}, "id", 200, None, 0.1)
        with patch("eval.probe_api.APIPartner.respond", return_value=response):
            code = probe("https://example.invalid/v1", ["mock"], self.path)
        self.assertEqual(code, 0)
        self.assertTrue(json.loads(self.path.read_text())["exact_action_pass"])


if __name__ == "__main__":
    unittest.main()
