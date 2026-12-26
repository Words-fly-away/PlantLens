import unittest

from pipeline.auto_retrain import _quality_gate


class TestAutoRetrainQualityGate(unittest.TestCase):
    def test_new_class_recall_is_required(self):
        metrics = {"best": {"test_top1": 0.85}, "per_class": {"22": {"recall": 0.65}}}
        ok, problems = _quality_gate(metrics, [22], 0.70, 0.70)
        self.assertFalse(ok)
        self.assertTrue(any("新类别" in p for p in problems))

    def test_old_class_regression_is_blocked(self):
        metrics = {"best": {"test_top1": 0.85}, "per_class": {"0": {"recall": 0.80}, "22": {"recall": 0.80}}}
        baseline = {"per_class": {"0": {"recall": 0.90}}}
        ok, problems = _quality_gate(metrics, [22], 0.70, 0.70, baseline, max_old_recall_drop=0.05)
        self.assertFalse(ok)
        self.assertTrue(any("旧类别" in p for p in problems))

    def test_good_bundle_passes(self):
        metrics = {"best": {"test_top1": 0.85}, "per_class": {"0": {"recall": 0.88}, "22": {"recall": 0.80}}}
        baseline = {"per_class": {"0": {"recall": 0.90}}}
        ok, problems = _quality_gate(metrics, [22], 0.70, 0.70, baseline, max_old_recall_drop=0.05)
        self.assertTrue(ok)
        self.assertEqual(problems, [])


if __name__ == "__main__":
    unittest.main()
