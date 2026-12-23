"""Run from the repository root with python -m unittest matcher.test_matcher."""

import unittest

from .fusion import assess, verdict
from .methods import decision, raw
from .replay import aggregate


def example():
    def candidate(score):
        return dict(
            g=score,
            detail=score,
            coarse=score,
            d=[20, 20],
            d2=[20, 20],
            d3=[20, 20],
            tiles=[score] * 16,
            sift=dict(count=0, spread=0, shift=None),
            local=[[score, [20, 20, 164, 164]]],
        )

    return dict(
        id="example",
        vis={k: candidate(0.41 if k == "C" else 0.05) for k in "ABCD"},
        evidence=[dict(source="point", label="河流", xyxy=[0, 0, 144, 144])],
    )


class Matching(unittest.TestCase):
    def test_supported(self):
        d = assess(example(), ablation="without_logit")
        self.assertEqual((d["choice"], d["candidates"]), ("C", "C"))
        self.assertEqual(verdict(d, "SIM-P1"), "ALERT")
        self.assertEqual(verdict(d, "SIM-S1"), "WITHIN_GRID")
        self.assertEqual(verdict(d, "unknown"), "REVIEW")

    def test_no_support(self):
        d = assess(example(), ablation="without_points")
        self.assertEqual((d["choice"], d["candidates"], d["spatial_choice"]), ("?", "ABCD", "C"))
        self.assertIn("no_supported_named_feature", d["reasons"])
        self.assertEqual(verdict(d, "SIM-P1"), "REVIEW")

    def test_near_tie(self):
        x = example()
        x["vis"]["A"] = x["vis"]["C"]
        d = assess(x)
        self.assertEqual(d["choice"], "?")
        self.assertIn("ambiguous_geometry", d["reasons"])

    def test_excluded_scores(self):
        x = example()
        first = assess(x, ablation="without_logit")
        x["signals"] = {
            order: {k: 100 if k == "A" else -100 for k in "ABCD"} for order in ["ABCD", "DCBA"]
        }
        self.assertEqual(first, assess(x, ablation="without_logit"))

    def test_missing_target(self):
        d = decision(raw(dict(single=None), "single"), {"min_score": 0.18, "min_gap": 0.04}, "SIM-P1")
        self.assertEqual(d["choice"], "?")
        self.assertIn("target_missing", d["flags"])

    def test_reused_controls(self):
        rows = [
            dict(fold="calibration", true=t, choices={"model": v})
            for t, v in [("X", "A"), ("X", "?"), ("A", "?"), ("C", "C")]
        ]
        self.assertEqual(
            aggregate(rows)["all"]["model"],
            dict(main=2, correct=1, wrong=0, undecided=1, controls=2, false_matches=1),
        )


if __name__ == "__main__":
    unittest.main()
