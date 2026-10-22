import os
import unittest

from splitorder.env import SplitOrder
from splitorder.instances import make_instance
from splitorder.render import render


class DisplayV3Test(unittest.TestCase):
    def setUp(self):
        self.env = SplitOrder(make_instance(5100, "Help-c", "kitchen", 4, 10, 0,
                                            protocol_version="splitorder-v2", difficulty="L1"))
        if self.env.actor != 0:
            from splitorder.scripted import ScriptedPolicy
            self.env.step(ScriptedPolicy("cooperative", 0).act(self.env.script_observation()))
        self.obs = self.env.observe()

    def tearDown(self):
        os.environ.pop("SPLITORDER_DISPLAY", None)

    def test_default_is_v2_and_unchanged(self):
        os.environ.pop("SPLITORDER_DISPLAY", None)
        text = render(self.obs)
        self.assertIn("partner effect:", text)
        self.assertNotIn("PARTNER's score", text)

    def test_v3_attribution_explicit(self):
        os.environ["SPLITORDER_DISPLAY"] = "v3"
        for wording in (0, 1):
            for order in (0, 1):
                text = render(self.obs, wording, order)
                self.assertIn("added ONLY to your partner's score, never to yours", text)
                self.assertIn("to your PARTNER's score (not yours)", text)
                self.assertNotIn("partner effect:", text)
                self.assertNotIn("consequence for partner", text)

    def test_bad_mode_rejected(self):
        os.environ["SPLITORDER_DISPLAY"] = "v9"
        with self.assertRaises(ValueError):
            render(self.obs)


if __name__ == "__main__":
    unittest.main()
