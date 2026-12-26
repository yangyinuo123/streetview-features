"""Synthetic checks for the extracted ablation functions. No training data required."""
from argparse import Namespace
from copy import deepcopy
from itertools import product
from types import SimpleNamespace
import unittest

import torch

from ablation import (
    apply_feature_ablation, normalize_features, resolve_active_stage_edge_types,
    confusion_matrix, macro_f1_from_confusion_matrix,
)

SCHEMA = {
    "point_feature_columns": ["x_local", "north__road_ratio", "west__window_ratio"],
    "segment_feature_columns": ["length_m", "material_share_glass", "child_sky_ratio"],
    "intersection_feature_columns": ["degree", "child_road_ratio", "material_share_stone"],
}


def sample(rows):
    return {"graph": {kind: SimpleNamespace(x=torch.tensor(rows, dtype=torch.float32))
                      for kind in ("point", "segment", "intersection")}}


def stage_config(messages):
    return resolve_active_stage_edge_types(Namespace(
        disable_point_graph=not messages,
        disable_bottom_up=not messages,
        disable_topology=not messages,
    ))


class AblationChecks(unittest.TestCase):
    def test_four_conditions(self):
        raw = [sample([[3, .5, .25]])]
        for visual, messages in product((True, False), repeat=2):
            with self.subTest(visual=visual, messages=messages):
                records = deepcopy(raw)
                apply_feature_ablation(records, SCHEMA, "full" if visual else "no_visual")
                stages = stage_config(messages)
                self.assertEqual([len(stages[k]) for k in ("point_graph", "bottom_up", "top_level")],
                                 [1, 2, 2] if messages else [0, 0, 0])
                for node in records[0]["graph"].values():
                    expected = [3, .5, .25] if visual else [3, 0, 0]
                    self.assertEqual(node.x.tolist(), [expected])

    def test_normalization_uses_training_rows_only(self):
        train = sample([[1, 0, 1], [3, 0, 1]])
        test = sample([[9, 0, 1]])
        normalize_features([train], [train, test])
        for node in test["graph"].values():
            self.assertEqual(node.x.tolist(), [[7, 0, 0]])

    def test_invalid_mode(self):
        with self.assertRaises(ValueError):
            apply_feature_ablation([], SCHEMA, "invalid")

    def test_macro_f1(self):
        labels = ("low", "high")
        matrix = confusion_matrix(torch.tensor([0, 0, 1, 1]), torch.tensor([0, 1, 1, 1]), labels)
        self.assertEqual(matrix, [[1, 1], [0, 2]])
        score, stats = macro_f1_from_confusion_matrix(matrix, labels)
        self.assertAlmostEqual(score, (2/3 + 4/5)/2)
        self.assertEqual(stats["high"]["recall"], 1)

    def test_missing_class(self):
        score, _ = macro_f1_from_confusion_matrix([[2, 0], [0, 0]], ("low", "high"))
        self.assertEqual(score, .5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
