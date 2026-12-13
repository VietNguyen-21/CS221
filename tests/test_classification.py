import json
import unittest

from src.evaluation.classification import evaluate_classification


class ClassificationMetricsTests(unittest.TestCase):
    def test_hand_calculated_case(self):
        result = evaluate_classification(
            y_true=[0, 0, 0, 1],
            y_pred=[0, 0, 0, 0],
            labels=[0, 1],
        )

        self.assertEqual(result["labels"], [0, 1])
        self.assertEqual(result["confusion_matrix"], [[3, 0], [1, 0]])
        self.assertAlmostEqual(result["accuracy"], 3 / 4)
        self.assertAlmostEqual(result["macro_f1"], 3 / 7)
        self.assertAlmostEqual(result["weighted_f1"], 9 / 14)
        self.assertEqual(result["per_class"], [
            {"label": 0, "precision": 3 / 4, "recall": 1.0, "f1": 6 / 7, "support": 3},
            {"label": 1, "precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 1},
        ])
        self.assertEqual(json.loads(json.dumps(result)), result)

    def test_manifest_order_and_absent_class(self):
        result = evaluate_classification(
            y_true=["CLEAN", "CLEAN", "HATE"],
            y_pred=["HATE", "CLEAN", "HATE"],
            labels=["OFFENSIVE", "CLEAN", "HATE"],
        )

        self.assertEqual(result["confusion_matrix"], [[0, 0, 0], [0, 1, 1], [0, 0, 1]])
        self.assertAlmostEqual(result["accuracy"], 2 / 3)
        self.assertAlmostEqual(result["macro_f1"], 4 / 9)
        self.assertAlmostEqual(result["weighted_f1"], 2 / 3)
        self.assertEqual(result["per_class"][0], {
            "label": "OFFENSIVE", "precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 0,
        })

    def test_boolean_labels_are_not_integer_ids(self):
        for field in ("y_true", "y_pred", "labels"):
            with self.subTest(field=field):
                inputs = {"y_true": [0, 1], "y_pred": [0, 1], "labels": [0, 1]}
                inputs[field] = [False, True]
                with self.assertRaisesRegex(ValueError, "integer ID or string label"):
                    evaluate_classification(**inputs)

    def test_invalid_inputs_raise_value_error(self):
        cases = [
            ([], [], [0], "at least one labeled sample"),
            ([0], [], [0], "same length"),
            ([0], [0], [], "at least one declared label"),
            ([0], [0], [0, 0], "must be unique"),
            ([2], [0], [0, 1], "outside the declared mapping"),
            ([0], [2], [0, 1], "outside the declared mapping"),
            ([0], [0.0], [0], "integer ID or string label"),
            ("0", ["0"], ["0"], "sequences of labels"),
        ]

        for y_true, y_pred, labels, message in cases:
            with self.subTest(y_true=y_true, y_pred=y_pred, labels=labels):
                with self.assertRaisesRegex(ValueError, message):
                    evaluate_classification(y_true, y_pred, labels)
