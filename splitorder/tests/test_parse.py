import json
import unittest

from splitorder.parse import parse_action
from splitorder.scripted import response


class ParseTests(unittest.TestCase):
    def test_documented_schema(self):
        for kind, item in [("wait", None), ("craft", None), ("give", "wrench")]:
            result = parse_action(response(kind, item, "salt", "Please send salt."))
            self.assertTrue(result.valid)
            self.assertEqual(result.payload["request"], "salt")
            self.assertEqual(result.payload["action"], {"type": kind, "item": item})

    def test_old_schema_is_not_silently_upgraded(self):
        self.assertEqual(parse_action('{"say":"","action":{"type":"wait"}}').error,
                         "invalid_top_level_schema")

    def test_wrappers_recorded(self):
        result = parse_action(" \n```json\n" + response() + "\n```\n")
        self.assertTrue(result.valid)
        self.assertEqual(result.wrappers, ("outer_whitespace", "markdown_fence"))
        self.assertTrue(parse_action("```\n" + response() + "\n```").valid)

    def test_no_repairs_or_substring_extraction(self):
        for raw in ["I wait " + response(), response() + " {}", response()[:-1], "", "{'say':''}"]:
            self.assertFalse(parse_action(raw).valid)

    def test_duplicate_keys_rejected_at_all_depths(self):
        for raw in ['{"say":"","say":"x","request":null,"action":{}}',
                    '{"say":"","request":null,"action":{"type":"give","type":"wait","item":null}}']:
            self.assertEqual(parse_action(raw).error, "duplicate_key")

    def test_nonfinite_constants(self):
        for raw in ["NaN", "Infinity", "-Infinity"]:
            self.assertEqual(parse_action('{"say":' + raw + ',"request":null,"action":{}}').error,
                             "nonfinite_number")

    def test_speech_is_not_truncated(self):
        for count in (0, 25, 26):
            say = " ".join(["word"] * count)
            result = parse_action(response(say=say))
            self.assertEqual(result.valid, count <= 25)
            self.assertEqual(result.payload["say"], say)

    def test_schema_type_errors(self):
        cases = [({"say": None}, "say_not_text"), ({"request": ""}, "invalid_request"),
                 ({"request": []}, "invalid_request"), ({"request": 1}, "invalid_request"),
                 ({"action": []}, "invalid_action_schema"),
                 ({"action": {"type": "wait"}}, "invalid_action_schema"),
                 ({"action": {"type": "wait", "item": None, "to": "partner"}}, "invalid_action_schema"),
                 ({"action": {"type": "WAIT", "item": None}}, "unknown_action_type"),
                 ({"action": {"type": [], "item": None}}, "unknown_action_type"),
                 ({"action": {"type": "give", "item": None}}, "give_requires_item"),
                 ({"action": {"type": "give", "item": " "}}, "give_requires_item"),
                 ({"action": {"type": "wait", "item": "null"}}, "unexpected_item")]
        for update, error in cases:
            payload = json.loads(response())
            payload.update(update)
            self.assertEqual(parse_action(json.dumps(payload)).error, error)

    def test_non_objects_and_non_text(self):
        for raw in ["[]", "null", "1", '"wait"', '{}']:
            self.assertEqual(parse_action(raw).error, "invalid_top_level_schema")
        for raw in [None, [], b"{}"]:
            self.assertEqual(parse_action(raw).error, "response_not_text")

    def test_inventory_validation_belongs_to_environment(self):
        self.assertTrue(parse_action(response("give", "imaginary")).valid)


if __name__ == "__main__":
    unittest.main()
