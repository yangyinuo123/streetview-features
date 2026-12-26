# Training example

## Code provenance

[engine.py](engine.py) retains four functions from the collaborative training script. Task metadata is reduced to two target indices. Research thresholds, filesystem settings and dataset loaders are excluded.

| Function | Purpose |
| --- | --- |
| encode_targets | Convert continuous values into class IDs using task and node type settings. |
| compute_loss_and_labels | Average the per-type cross-entropies and collect class predictions. |
| train_one_epoch | Run heterogeneous batches through the model, backpropagate and update parameters. |
| evaluate | Aggregate losses separately by node type and pool predictions for the confusion matrix, accuracy and macro-F1. |

## Public demonstration

[demo.py](demo.py) and [test_training.py](test_training.py) were written for this repository with AI assistance. The compact model sends observation-point messages to segments and intersections, then exchanges messages between the two upper node types. It omits the full research architecture, including the point-to-point stage. Switching off messages leaves only per-node encoders and classifiers.

Sixteen generated graphs use seeds 0 through 15. Each graph contains three roads, four junctions and seven observation points. All features and targets are synthetic. The two target columns are arbitrary mixtures of generated features with a fixed cutoff of 0.5. Their names match the training interface and do not represent observations of real people or locations.

Each condition uses the same 10 training, 3 validation and 3 test graphs. Visual ablation masks selected columns before normalization. Statistics come from the training split only. Training runs for five epochs and keeps the lowest-validation-loss state in memory. No weights are written to disk.

## Validation

Run the commands in the [repository README](../README.md) from the repository root. The tests check the equal weighting of differently sized node groups, updates to attention parameters and evaluation counts on held-out graphs. The demo exercises the training interface and cannot reproduce the study's results.
