"""Selected experiment utilities from a collaborative urban graph study.

Works on graph-like objects with graph[node_type].x tensors.
Masking and normalization mutate records. Copy the baseline before each run.
"""
from __future__ import annotations

import argparse

import torch

POINT_SEMANTIC_COLUMNS = (
    "road_ratio",
    "sidewalk_ratio",
    "vegetation_ratio",
    "terrain_ratio",
    "pole_ratio",
    "structure_ratio",
    "sky_ratio",
    "window_ratio",
)

BASE_POINT_FEATURE_COLUMNS = (
    "x_local",
    "y_local",
    "parent_type_flag",
)

REL_SEGMENT_TO_INTERSECTION = ("segment", "connects", "intersection")

REL_INTERSECTION_TO_SEGMENT = ("intersection", "connected_by", "segment")

REL_POINT_TO_SEGMENT = ("point", "belongs_to_segment", "segment")

REL_POINT_TO_INTERSECTION = ("point", "belongs_to_intersection", "intersection")

REL_POINT_TO_POINT = ("point", "adjacent_to", "point")

POINT_GRAPH_EDGE_TYPES = (
    REL_POINT_TO_POINT,
)

BOTTOM_UP_EDGE_TYPES = (
    REL_POINT_TO_SEGMENT,
    REL_POINT_TO_INTERSECTION,
)

TOP_LEVEL_EDGE_TYPES = (
    REL_SEGMENT_TO_INTERSECTION,
    REL_INTERSECTION_TO_SEGMENT,
)

def resolve_active_stage_edge_types(args: argparse.Namespace) -> dict[str, tuple[tuple[str, str, str], ...]]:
    return {
        "point_graph": () if args.disable_point_graph else POINT_GRAPH_EDGE_TYPES,
        "bottom_up": () if args.disable_bottom_up else BOTTOM_UP_EDGE_TYPES,
        "top_level": () if args.disable_topology else TOP_LEVEL_EDGE_TYPES,
    }

def normalize_features(
    train_records: list[dict[str, object]],
    all_records: list[dict[str, object]],
) -> dict[str, dict[str, list[float]]]:
    summary: dict[str, dict[str, list[float]]] = {}
    for node_type in ("segment", "intersection", "point"):
        tensors = [record["graph"][node_type].x for record in train_records if record["graph"][node_type].x.numel() > 0]
        if not tensors:
            continue
        stacked = torch.cat(tensors, dim=0)
        mean = stacked.mean(dim=0)
        std = stacked.std(dim=0, unbiased=False)
        std = torch.where(std < 1e-6, torch.ones_like(std), std)
        for record in all_records:
            graph = record["graph"]
            if graph[node_type].x.numel() > 0:
                graph[node_type].x = (graph[node_type].x - mean) / std
        summary[node_type] = {"mean": mean.tolist(), "std": std.tolist()}
    return summary

def apply_feature_ablation(
    graph_records: list[dict[str, object]],
    dataset_summary: dict[str, object],
    feature_ablation: str,
) -> dict[str, object]:
    mode = str(feature_ablation)
    if mode == "full":
        return {"mode": mode, "masked_columns": {}}

    segment_columns = list(dataset_summary.get("segment_feature_columns", []))
    intersection_columns = list(dataset_summary.get("intersection_feature_columns", []))
    point_columns = list(dataset_summary.get("point_feature_columns", []))
    top_visual_prefixes = ("material_share_", "child_")
    point_visual_markers = tuple(f"__{column}" for column in POINT_SEMANTIC_COLUMNS)

    def matching_indices(columns: list[str], predicate) -> list[int]:
        return [idx for idx, column in enumerate(columns) if predicate(str(column))]

    if mode == "no_visual":
        segment_indices = matching_indices(segment_columns, lambda column: column.startswith(top_visual_prefixes))
        intersection_indices = matching_indices(intersection_columns, lambda column: column.startswith(top_visual_prefixes))
        point_indices = matching_indices(point_columns, lambda column: any(column.endswith(marker) for marker in point_visual_markers))
    elif mode == "geometry_only":
        segment_keep = {"length_m", "start_x_local", "start_y_local", "end_x_local", "end_y_local"}
        intersection_keep = {"degree", "x_local", "y_local"}
        point_keep = set(BASE_POINT_FEATURE_COLUMNS)
        segment_indices = matching_indices(segment_columns, lambda column: column not in segment_keep)
        intersection_indices = matching_indices(intersection_columns, lambda column: column not in intersection_keep)
        point_indices = matching_indices(point_columns, lambda column: column not in point_keep)
    else:
        raise ValueError(f"Unsupported feature ablation mode: {mode}")

    masked_by_node_type = {
        "segment": segment_indices,
        "intersection": intersection_indices,
        "point": point_indices,
    }
    columns_by_node_type = {
        "segment": segment_columns,
        "intersection": intersection_columns,
        "point": point_columns,
    }
    for record in graph_records:
        graph = record["graph"]
        for node_type, indices in masked_by_node_type.items():
            if not indices or graph[node_type].x.numel() == 0:
                continue
            graph[node_type].x[:, indices] = 0.0

    return {
        "mode": mode,
        "masked_columns": {
            node_type: [columns_by_node_type[node_type][idx] for idx in indices]
            for node_type, indices in masked_by_node_type.items()
        },
    }

def confusion_matrix(y_true: torch.Tensor, y_pred: torch.Tensor, class_labels: tuple[str, ...]) -> list[list[int]]:
    matrix = [[0 for _ in class_labels] for _ in class_labels]
    for true_value, pred_value in zip(y_true.tolist(), y_pred.tolist()):
        matrix[int(true_value)][int(pred_value)] += 1
    return matrix

def macro_f1_from_confusion_matrix(
    matrix: list[list[int]],
    class_labels: tuple[str, ...],
) -> tuple[float, dict[str, dict[str, float]]]:
    per_class: dict[str, dict[str, float]] = {}
    f1_values: list[float] = []
    for class_index, class_name in enumerate(class_labels):
        tp = matrix[class_index][class_index]
        fp = sum(matrix[row][class_index] for row in range(len(class_labels))) - tp
        fn = sum(matrix[class_index][col] for col in range(len(class_labels))) - tp
        support = sum(matrix[class_index])
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        per_class[class_name] = {"support": float(support), "precision": precision, "recall": recall, "f1": f1}
        f1_values.append(f1)
    return sum(f1_values) / len(f1_values), per_class
