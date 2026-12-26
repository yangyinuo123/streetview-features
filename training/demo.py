"""Small, synthetic system for exercising the shared training functions on CPU."""
from copy import deepcopy
import torch
from torch import nn
from torch_geometric.data import HeteroData
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GATv2Conv

from experiments.ablation import (
    REL_POINT_TO_SEGMENT, REL_POINT_TO_INTERSECTION, REL_SEGMENT_TO_INTERSECTION,
    REL_INTERSECTION_TO_SEGMENT, apply_feature_ablation, normalize_features,
)
from training.engine import TOP_NODE_TYPES, TASK_SPECS, train_one_epoch, evaluate

SCHEMA = {
    "segment_feature_columns": ["length_m", "child_sky_ratio"],
    "intersection_feature_columns": ["degree", "child_road_ratio"],
    "point_feature_columns": ["x_local", "north__sky_ratio"],
}
LABELS = ("low", "high")
CONFIG = {"label_mode": "binary", "tasks": {
    task: {"node_types": {kind: {"threshold": 0.5} for kind in TOP_NODE_TYPES}}
    for task in TASK_SPECS
}}


def make_graph(seed):
    """Generate an artificial three-road chain with four junctions and seven views."""
    rng = torch.Generator().manual_seed(seed)
    g = HeteroData()
    g["point"].x = torch.rand(7, 2, generator=rng)
    for kind, size in (("segment", 3), ("intersection", 4)):
        x = torch.rand(size, 2, generator=rng)
        g[kind].x = x
        g[kind].y = torch.stack((0.65*x[:, 0] + 0.35*x[:, 1],
                                 0.35*x[:, 0] + 0.65*x[:, 1]), dim=1)
    links = torch.tensor([[0, 0, 1, 1, 2, 2], [0, 1, 1, 2, 2, 3]])
    edges = {
        REL_POINT_TO_SEGMENT: torch.tensor([[0, 1, 2], [0, 1, 2]]),
        REL_POINT_TO_INTERSECTION: torch.tensor([[3, 4, 5, 6], [0, 1, 2, 3]]),
        REL_SEGMENT_TO_INTERSECTION: links,
        REL_INTERSECTION_TO_SEGMENT: links.flip(0),
    }
    for relation, index in edges.items():
        g[relation].edge_index = index
        g[relation].edge_attr = torch.ones(index.size(1), 1)
    return g


class DemoGAT(nn.Module):
    """Compact demonstration adapter, separate from the full research architecture."""
    def __init__(self, messages):
        super().__init__()
        self.messages = messages
        self.encode = nn.ModuleDict({k: nn.Linear(2, 8) for k in (*TOP_NODE_TYPES, "point")})
        self.attention = nn.ModuleList([
            GATv2Conv((8, 8), 8, edge_dim=1, add_self_loops=False) for _ in range(4)
        ])
        self.out = nn.ModuleDict({k: nn.Linear(8, 2) for k in TOP_NODE_TYPES})

    def forward(self, x, edges, attrs):
        h = {k: self.encode[k](v).relu() for k, v in x.items()}
        if self.messages:
            for i, pair in enumerate(((REL_POINT_TO_SEGMENT, REL_POINT_TO_INTERSECTION),
                                      (REL_SEGMENT_TO_INTERSECTION, REL_INTERSECTION_TO_SEGMENT))):
                updated = {}
                for j, rel in enumerate(pair):
                    src, _, dst = rel
                    message = self.attention[2*i+j]((h[src], h[dst]), edges[rel], attrs[rel])
                    updated[dst] = (h[dst] + message).relu()
                h.update(updated)
        return {k: self.out[k](h[k]) for k in TOP_NODE_TYPES}


def run(task, visual=True, messages=True):
    torch.manual_seed(42)
    records = [{"graph": make_graph(seed)} for seed in range(16)]
    apply_feature_ablation(records, SCHEMA, "full" if visual else "no_visual")
    normalize_features(records[:10], records)
    graphs = [r["graph"] for r in records]
    train, val, test = [DataLoader(part, batch_size=5) for part in
                        (graphs[:10], graphs[10:13], graphs[13:])]
    model = DemoGAT(messages)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    best_loss = float("inf")
    best = None
    device = torch.device("cpu")
    for _ in range(5):
        train_one_epoch(model, train, optimizer, device, task, CONFIG)
        metrics = evaluate(model, val, device, task, CONFIG, LABELS)
        if metrics["loss"] < best_loss:
            best_loss = metrics["loss"]
            best = deepcopy(model.state_dict())
    if best is None:
        raise RuntimeError("No finite validation loss")
    model.load_state_dict(best)
    return evaluate(model, test, device, task, CONFIG, LABELS)


if __name__ == "__main__":
    torch.set_num_threads(1)
    print("Synthetic demonstration only. Scores are unrelated to the NYC study.")
    for task in TASK_SPECS:
        for visual, messages in [(True, True), (False, True), (True, False), (False, False)]:
            scores = run(task, visual, messages)
            print(f"{task:10} visual={visual!s:5} messages={messages!s:5} "
                  f"loss={scores['loss']:.3f} macro-F1={scores['macro_f1']:.3f}")
