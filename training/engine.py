"""Selected functions from the collaborative GATv2 training pipeline.

The public example supplies its own task metadata and synthetic labels.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.loader import DataLoader

from experiments.ablation import confusion_matrix, macro_f1_from_confusion_matrix

TOP_NODE_TYPES = ("segment", "intersection")
TASK_SPECS = {"crime": {"target_index": 0}, "pedestrian": {"target_index": 1}}


def encode_targets(
    values: torch.Tensor,
    node_type: str,
    task_name: str,
    label_config: dict[str, object],
) -> torch.Tensor:
    task_config = label_config["tasks"][task_name]
    if label_config["label_mode"] == "binary":
        threshold = float(task_config["node_types"][node_type]["threshold"])
        return (values.reshape(-1) > threshold).to(dtype=torch.long)

    thresholds = task_config["node_types"][node_type]
    low_upper = float(thresholds["low_upper"])
    mid_upper = float(thresholds["mid_upper"])
    labels = torch.full((values.numel(),), 1, dtype=torch.long, device=values.device)
    labels = torch.where(values <= low_upper, torch.zeros_like(labels), labels)
    labels = torch.where(values > mid_upper, torch.full_like(labels, 2), labels)
    return labels


def compute_loss_and_labels(
    logits: dict[str, torch.Tensor],
    batch,
    task_name: str,
    label_config: dict[str, object],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, int], dict[str, torch.Tensor]]:
    loss_sums_by_type: dict[str, torch.Tensor] = {}
    counts_by_type: dict[str, int] = {}
    true_parts = []
    pred_parts = []
    target_index = int(TASK_SPECS[task_name]["target_index"])
    for node_type in TOP_NODE_TYPES:
        labels = encode_targets(batch[node_type].y[:, target_index], node_type, task_name, label_config)
        if labels.numel() == 0:
            continue
        loss_sums_by_type[node_type] = F.cross_entropy(logits[node_type], labels, reduction="sum")
        counts_by_type[node_type] = int(labels.numel())
        true_parts.append(labels)
        pred_parts.append(logits[node_type].argmax(dim=-1))
    if not loss_sums_by_type:
        raise ValueError("No supervised nodes were found in the current batch.")
    all_true = torch.cat(true_parts, dim=0)
    all_pred = torch.cat(pred_parts, dim=0)
    # Give segment and intersection equal supervision weight instead of weighting by node count.
    per_type_mean_losses = [
        loss_sums_by_type[node_type] / max(counts_by_type[node_type], 1)
        for node_type in TOP_NODE_TYPES
        if node_type in loss_sums_by_type
    ]
    loss = torch.stack(per_type_mean_losses).mean()
    return loss, all_true, all_pred, counts_by_type, loss_sums_by_type


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    task_name: str,
    label_config: dict[str, object],
) -> None:
    model.train()
    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(batch.x_dict, batch.edge_index_dict, batch.edge_attr_dict)
        loss, _, _, _, _ = compute_loss_and_labels(logits, batch, task_name, label_config)
        loss.backward()
        optimizer.step()


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    task_name: str,
    label_config: dict[str, object],
    class_labels: tuple[str, ...],
) -> dict[str, object]:
    model.eval()
    total_type_loss_sums = {node_type: 0.0 for node_type in TOP_NODE_TYPES}
    total_type_counts = {node_type: 0 for node_type in TOP_NODE_TYPES}
    total_count = 0
    y_true_parts = []
    y_pred_parts = []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            logits = model(batch.x_dict, batch.edge_index_dict, batch.edge_attr_dict)
            _, y_true, y_pred, counts_by_type, loss_sums_by_type = compute_loss_and_labels(
                logits,
                batch,
                task_name,
                label_config,
            )
            for node_type, count in counts_by_type.items():
                total_type_counts[node_type] += int(count)
                total_type_loss_sums[node_type] += float(loss_sums_by_type[node_type].item())
            total_count += y_true.numel()
            y_true_parts.append(y_true.cpu())
            y_pred_parts.append(y_pred.cpu())
    y_true = torch.cat(y_true_parts, dim=0) if y_true_parts else torch.empty((0,), dtype=torch.long)
    y_pred = torch.cat(y_pred_parts, dim=0) if y_pred_parts else torch.empty((0,), dtype=torch.long)
    matrix = confusion_matrix(y_true, y_pred, class_labels) if y_true.numel() > 0 else [[0 for _ in class_labels] for _ in class_labels]
    macro_f1, per_class = macro_f1_from_confusion_matrix(matrix, class_labels)
    accuracy = float((y_true == y_pred).float().mean().item()) if y_true.numel() > 0 else 0.0
    node_type_mean_losses = {
        node_type: (total_type_loss_sums[node_type] / total_type_counts[node_type]) if total_type_counts[node_type] > 0 else None
        for node_type in TOP_NODE_TYPES
    }
    available_type_losses = [value for value in node_type_mean_losses.values() if value is not None]
    return {
        "loss": (sum(available_type_losses) / len(available_type_losses)) if available_type_losses else 0.0,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "confusion_matrix": matrix,
        "per_class": per_class,
        "sample_count": total_count,
        "node_type_sample_counts": total_type_counts,
        "node_type_mean_losses": node_type_mean_losses,
    }
