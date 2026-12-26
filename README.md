# Street-view feature extraction

How much of a street view is occupied by windows? How much of the visible structure is glazing? The same window pixels give different answers depending on the denominator.

This standalone Python module extracts numerical features from two aligned segmentation masks. It adapts the feature extraction component of a collaborative urban computing project. The example uses synthetic data. No research images, trained models, graph training code or manuscript are included.

## Quick start

Install NumPy with `python -m pip install -r requirements.txt` and run the following from the repository directory.

```python
from streetview_features import extract_features

# Top row: two building pixels. Bottom row: road and sky.
semantic = [[2, 2], [0, 10]]
# Brick and window on the building. Other labels are masked out.
materials = [[3, 15], [0, 0]]
row = extract_features(semantic, materials)
print(row["window_ratio"])               # 0.25
print(row["window_ratio_in_structure"])  # 0.5
print(row["material_share_masonry"])     # 0.5
```

## Inputs and outputs

- Pass one view at a time. Use aligned, nonempty masks with integer values in the range 0–255. Raw photographs require segmentation first.
- The semantic mask accepts class IDs or Cityscapes RGB colors. Buildings, walls and fences (IDs 2, 3 and 4) form the structure mask. Unrecognized colors contribute to the image size but do not match any group.
- The material mask is a 2D array of project-specific label IDs. See `BFMS_ID_TO_LABEL` and `LABEL_TO_MATERIAL_MACRO` for the mapping. Only material pixels inside the structure mask count.
- The function returns pixel counts and image fractions for seven semantic groups, two window fractions and ten material shares. Material shares use only mapped material pixels as the denominator. If none are mapped, all shares are zero.
- Views with no structural pixels return `None`, matching the original batch processing rule. For multiple viewing directions, retain each result with its own view identifier.

## Tests

Run `python -m unittest -v` to check masking, RGB conversion, missing structures, unmapped labels and mismatched input dimensions.
