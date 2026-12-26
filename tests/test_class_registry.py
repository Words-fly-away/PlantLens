import json
import tempfile
import unittest
from pathlib import Path

from pipeline.class_registry import append_plant_class, atomic_write_json, load_registry, validate_registry


class TestClassRegistry(unittest.TestCase):
    def base(self):
        return {"task": "test", "num_classes": 2, "classes": [
            {"id": 0, "zh": "银杏", "sci": "Ginkgo biloba"},
            {"id": 1, "zh": "非目标植物", "sci": "__other_plant__"},
        ]}

    def test_append_keeps_existing_ids_and_updates_count(self):
        out = append_plant_class(self.base(), {"zh": "梅花", "sci": "Prunus mume"})
        self.assertEqual([c["id"] for c in out["classes"]], [0, 1, 2])
        self.assertEqual(out["num_classes"], 3)
        self.assertEqual(out["classes"][2]["zh"], "梅花")

    def test_duplicate_is_rejected(self):
        with self.assertRaises(ValueError):
            append_plant_class(self.base(), {"zh": "银杏", "sci": "Ginkgo biloba"})

    def test_atomic_json_round_trip(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "classes.json"
            atomic_write_json(path, self.base())
            self.assertEqual(load_registry(path)["num_classes"], 2)

    def test_non_contiguous_ids_are_rejected(self):
        bad = self.base()
        bad["classes"][1]["id"] = 3
        with self.assertRaises(ValueError):
            validate_registry(bad)


if __name__ == "__main__":
    unittest.main()
