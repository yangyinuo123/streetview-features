# Street-view features, GATv2 training and ablation studies

How much do street images contribute to predictions of crime risk and pedestrian activity? We studied this question across 220 sample areas in New York City. Our graphs linked street-view observation points to road segments and intersections.

[Image features](streetview_features.py) · [Training functions](training/engine.py) · [Synthetic demo](training/demo.py) · [Ablation controls](experiments/ablation.py)

## Contributions

| Contributor | Work on the study |
| --- | --- |
| Yinuo Yang | Extracted visual features from street-view images and helped link observation points to road segments and intersections. |
| Research partner | Led data processing and construction of the heterogeneous graphs. |
| Both researchers | Modified the training code, trained and debugged the GATv2 models for both tasks, and ran the ablation experiments to assess visual features and graph message passing. |

The training functions are excerpts from our shared research code. Individual contributions overlap. The public demo uses a new, simplified model and synthetic graphs. It contains no study records, real images, learned weights or unpublished manuscript.

## Train on synthetic graphs

From the repository root, use Python 3.10 or later in a fresh environment.

```bash
python -m pip install -r training/requirements.txt
python -m training.demo
python -m unittest discover -s training -p "test_training.py" -v
```

[Training and evaluation](training/engine.py) includes target encoding, loss computation, gradient updates and evaluation. Road segments can outnumber intersections in a batch. To keep either type from dominating by count, the training loop computes a mean cross-entropy for each type present and then averages those means.

[The CPU demo](training/demo.py) trains both tasks under the four conditions below. It selects a checkpoint using validation loss before evaluating on held-out synthetic graphs. The printed metrics are only a check that training works. [Implementation notes and test scope](training/README.md)

## Comparing four model configurations

We varied the availability of visual features and the use of graph message passing while keeping data splits, training hyperparameters and model selection criteria fixed.

| Configuration | Visual features | Message passing |
| --- | --- | --- |
| Full GATv2 | On | On |
| Without visual features | Off | On |
| Without message passing | On | Off |
| Without both | Off | Off |

A street image contributes information at more than one level of the graph. Removing only the directional features at observation points would leave visual summaries on road segments and intersections. The masking function therefore also zeros out those summaries and material shares. It reports which columns it changed so each run can be checked.

The stage selector controls communication between observation points, from points to their parent nodes, and between road segments and intersections. The evaluation helpers compute a confusion matrix, per-class precision, recall and F1, and macro-F1.

### Run the experiment checks

Use Python 3.10 or later. Run these commands from the repository root. The ablation checks need PyTorch and can run without PyTorch Geometric.

```bash
python -m pip install -r experiments/requirements.txt
python -m unittest discover -s experiments -p "test_ablation.py" -v
```

The tests use synthetic tensors to check the four configurations, normalization with training statistics, invalid settings and metric calculations. They do not retrain the models or reproduce research scores. The full training pipeline, study data, model weights and manuscript are excluded.

## Street-view feature extraction

How much of a street view is occupied by windows? How much of the visible structure is glazing? The same window pixels give different answers depending on the denominator.

### Quick start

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

### Inputs and outputs

- Pass one view at a time. Use aligned, nonempty masks with integer values in the range 0–255. Raw photographs require segmentation first.
- The semantic mask accepts class IDs or Cityscapes RGB colors. Buildings, walls and fences (IDs 2, 3 and 4) form the structure mask. Unrecognized colors contribute to the image size but do not match any group.
- The material mask is a 2D array of project-specific label IDs. See `BFMS_ID_TO_LABEL` and `LABEL_TO_MATERIAL_MACRO` for the mapping. Only material pixels inside the structure mask count.
- The function returns pixel counts and image fractions for seven semantic groups, two window fractions and ten material shares. Material shares use only mapped material pixels as the denominator. If none are mapped, all shares are zero.
- Views with no structural pixels return `None`, matching the original batch processing rule. For multiple viewing directions, retain each result with its own view identifier.

### Feature extraction tests

Run `python -m unittest -v` to check masking, RGB conversion, missing structures, unmapped labels and mismatched input dimensions.
