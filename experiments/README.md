# GATv2 ablation and evaluation utilities

These functions come from a collaborative street safety and pedestrian activity study. The team compared models on road segments and intersections using four configurations. The code here isolates the experiment controls and evaluation logic. It does not include a fitted model or any study records.

| Configuration | Feature mode | Message passing |
| --- | --- | --- |
| Baseline | full | enabled |
| Without visual features | no_visual | enabled |
| Without message passing | full | disabled |
| Without both | no_visual | disabled |

## What changes across runs

A single image affects several places in the graph. Masking only the directional ratios at observation points would leave aggregated visual information on segments and intersections. The no_visual mode also masks child summaries and material shares on both upper node types. The helper returns the names of masked columns for inspection.

The stage selector controls links between observation points, from points to their parent nodes, and between segments and intersections. Turning all three stages off returns empty relation sets to the model builder. It does not delete the input nodes.

## Running the checks

Use Python 3.10+ and PyTorch. Run `python -m unittest discover -s . -p test_ablation.py -v` in this directory. The new tests use small synthetic tensors to check all four configurations, training-only normalization, invalid options, macro-F1 and missing classes.

For custom inputs, wrap each feature matrix in a node store with an x attribute, as shown in test_ablation.py. Start with a fresh copy per condition. Mask columns before normalization and fit means and standard deviations using only training records. Confusion matrix rows contain true labels and columns contain predictions. A class with no true or predicted instances receives zero F1.

The tests check implementation behavior. They do not reproduce model training, experimental scores or probability calibration.
