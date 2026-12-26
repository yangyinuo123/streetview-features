"""Extract features from a pair of aligned street-view segmentation masks."""

from collections import Counter

import numpy as np


CITYSCAPES_COLORS = {
    0: (128, 64, 128),
    1: (244, 35, 232),
    2: (70, 70, 70),
    3: (102, 102, 156),
    4: (190, 153, 153),
    5: (153, 153, 153),
    6: (250, 170, 30),
    7: (220, 220, 0),
    8: (107, 142, 35),
    9: (152, 251, 152),
    10: (70, 130, 180),
    11: (220, 20, 60),
    12: (255, 0, 0),
    13: (0, 0, 142),
    14: (0, 0, 70),
    15: (0, 60, 100),
    16: (0, 80, 100),
    17: (0, 0, 230),
    18: (119, 11, 32),
}


FEATURE_GROUPS = {
    "road": [0],
    "sidewalk": [1],
    "vegetation": [8],
    "terrain": [9],
    "pole": [5, 6, 7],
    "structure": [2, 3, 4],
    "sky": [10],
}


BFMS_ID_TO_LABEL = {
    0: "Background",
    1: "Wood/Bamboo",
    2: "Ground tile",
    3: "Brick",
    4: "Cardboard/Paper",
    5: "Tree",
    6: "Roof tile",
    7: "Ceramic",
    8: "Chalkboard/Blackboard",
    9: "Asphalt",
    10: "Cement/Concrete",
    11: "Composite decorative board",
    12: "Rammed earth",
    13: "Fabric/Cloth",
    14: "Water",
    15: "Windows with metal fences",
    16: "Foliage",
    17: "Food",
    18: "Fur",
    19: "Pottery",
    20: "Glass",
    21: "Hair",
    22: "Roofing waterproof material",
    23: "Ice",
    24: "Leather",
    25: "Carved brick",
    26: "Metal",
    27: "Mirror",
    28: "Enamel",
    29: "Paint/Coating/Plaster",
    30: "Window screen",
    31: "Whiteboard",
    32: "Photograph/Painting/Airbrushed fabric",
    33: "Plastic, clear",
    34: "Plastic, non-clear",
    35: "Rubber/Latex",
    36: "Sand",
    37: "Skin/Lips",
    38: "Sky",
    39: "Snow",
    40: "Engineered Stone/Imitation Stone",
    41: "Soil/Mud",
    42: "Natural Stone",
}


WINDOW_LABEL_IDS = [15, 20, 30, 33]


LABEL_TO_MATERIAL_MACRO = {
    1: "wood_bamboo",
    3: "masonry",
    6: "ceramic_tile",
    7: "ceramic_tile",
    10: "concrete",
    11: "decorative_board",
    12: "masonry",
    15: "glass_window",
    20: "glass_window",
    22: "roofing_waterproof",
    25: "masonry",
    26: "metal",
    29: "coating_plaster",
    30: "glass_window",
    33: "glass_window",
    40: "stone",
    42: "stone",
}


MATERIAL_NAME_COLUMNS = (
    "masonry",
    "coating_plaster",
    "concrete",
    "stone",
    "metal",
    "wood_bamboo",
    "ceramic_tile",
    "decorative_board",
    "roofing_waterproof",
    "glass",
)


def build_stage1_label_map(stage1_image):
    array = np.array(stage1_image)
    if array.ndim == 2:
        return array.astype(np.int16)
    if array.ndim == 3 and array.shape[2] == 1:
        return array[:, :, 0].astype(np.int16)

    rgb_image = array[:, :, :3].astype(np.uint8)
    h, w, _ = rgb_image.shape
    label_map = np.full((h, w), -1, dtype=np.int16)
    for class_id, rgb in CITYSCAPES_COLORS.items():
        matches = np.all(rgb_image == np.array(rgb, dtype=np.uint8), axis=-1)
        label_map[matches] = class_id
    return label_map


def safe_ratio(count, total):
    if total <= 0:
        return 0.0
    return float(count) / float(total)


def summarize_materials(stage2_map, structure_mask, stage2_legend):
    structure_pixels = stage2_map[structure_mask]
    counter = Counter(int(v) for v in structure_pixels.tolist())

    window_pixels = sum(counter[label_id] for label_id in WINDOW_LABEL_IDS if label_id in counter)

    material_counter = Counter()
    for label_id, count in counter.items():
        if label_id in WINDOW_LABEL_IDS:
            continue
        material_counter[label_id] = count

    top_materials = material_counter.most_common(2)
    while len(top_materials) < 2:
        top_materials.append((None, 0))

    rows = []
    structure_total = int(structure_mask.sum())
    for label_id, count in top_materials:
        if label_id is None:
            rows.append({
                "label_id": "",
                "label_name": "",
                "rgb": "",
                "ratio_in_structure": 0.0,
                "macro_group": "",
            })
            continue

        rgb = stage2_legend.get(label_id, (0, 0, 0))
        macro_group = LABEL_TO_MATERIAL_MACRO.get(label_id, "unmapped")
        rows.append({
            "label_id": int(label_id),
            "label_name": BFMS_ID_TO_LABEL.get(label_id, f"LABEL_{label_id}"),
            "rgb": f"{rgb[0]}_{rgb[1]}_{rgb[2]}",
            "ratio_in_structure": safe_ratio(count, structure_total),
            "macro_group": macro_group,
        })

    return rows, int(window_pixels), counter


def material_share_map_from_counter(raw_stage2_counter):
    grouped_counts = Counter()
    for label_id, count in raw_stage2_counter.items():
        macro_group = normalize_material_macro(LABEL_TO_MATERIAL_MACRO.get(label_id, "unknown"))
        if macro_group == "glass_window":
            macro_group = "glass"
        if macro_group not in MATERIAL_NAME_COLUMNS:
            continue
        grouped_counts[macro_group] += int(count)

    total = sum(grouped_counts.values())
    shares = {f"material_share_{name}": 0.0 for name in MATERIAL_NAME_COLUMNS}
    for name in MATERIAL_NAME_COLUMNS:
        shares[f"material_share_{name}"] = safe_ratio(grouped_counts.get(name, 0), total)
    return shares


def normalize_material_macro(value):
    text = str(value or "").strip().lower().replace("-", "_").replace(" ", "_").replace("/", "_")
    while "__" in text:
        text = text.replace("__", "_")
    return text


def extract_features(semantic, materials):
    """Return features for one view, or None if no structure is visible."""
    semantic = np.asarray(semantic)
    materials = np.asarray(materials)
    if semantic.ndim != 2 and not (semantic.ndim == 3 and semantic.shape[2] in (1, 3, 4)):
        raise ValueError("Expected a semantic label map or RGB/RGBA mask")
    if materials.shape != semantic.shape[:2] or not materials.size:
        raise ValueError("Expected aligned nonempty masks with 2D material IDs")
    if any(a.dtype.kind not in "iu" or a.min() < 0 or a.max() > 255
           for a in (semantic, materials)):
        raise ValueError("Use integer mask values from 0 to 255")
    labels = build_stage1_label_map(semantic)
    structure = np.isin(labels, FEATURE_GROUPS["structure"])
    if not structure.any():
        return None

    row = {}
    for name, ids in FEATURE_GROUPS.items():
        count = int(np.isin(labels, ids).sum())
        row[f"{name}_pixel_count"] = count
        row[f"{name}_ratio"] = safe_ratio(count, labels.size)
    _, windows, counts = summarize_materials(materials, structure, {})
    row.update(material_share_map_from_counter(counts))
    row["window_ratio"] = safe_ratio(windows, labels.size)
    row["window_ratio_in_structure"] = safe_ratio(windows, int(structure.sum()))
    return row
