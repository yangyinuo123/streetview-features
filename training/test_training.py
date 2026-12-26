"""Regression checks on generated graphs only."""
import unittest

import torch
from torch.nn.functional import cross_entropy
from torch_geometric.loader import DataLoader

from training.demo import CONFIG, DemoGAT, make_graph, run
from training.engine import compute_loss_and_labels, train_one_epoch


class TrainingTests(unittest.TestCase):
    def test_equal_type_weight_is_not_pooled_loss(self):
        graph = make_graph(0)
        logits = {"segment": torch.zeros(3, 2), "intersection": torch.zeros(4, 2)}
        graph["intersection"].y[:, 0] = 1
        logits["intersection"][:, 0] = 4
        loss, truth, _, counts, _ = compute_loss_and_labels(logits, graph, "crime", CONFIG)
        self.assertEqual(counts, {"segment": 3, "intersection": 4})
        expected = (cross_entropy(logits["segment"], truth[:3]) +
                    cross_entropy(logits["intersection"], truth[3:])) / 2
        torch.testing.assert_close(loss, expected)
        self.assertFalse(torch.isclose(loss, cross_entropy(torch.cat(list(logits.values())), truth)))

    def test_optimizer_updates_attention(self):
        torch.manual_seed(42)
        model = DemoGAT(True)
        before = [p.detach().clone() for p in model.attention.parameters()]
        loader = DataLoader([make_graph(7), make_graph(8)], batch_size=2)
        train_one_epoch(model, loader, torch.optim.Adam(model.parameters()),
                        torch.device("cpu"), "pedestrian", CONFIG)
        self.assertTrue(any(not torch.equal(a, b) for a, b in zip(before, model.attention.parameters())))

    def test_held_out_counts(self):
        result = run("crime")
        self.assertEqual(result["node_type_sample_counts"], {"segment": 9, "intersection": 12})
        self.assertEqual(sum(map(sum, result["confusion_matrix"])), 21)
        self.assertTrue(0 <= result["macro_f1"] <= 1)
