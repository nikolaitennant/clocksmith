# Models

`model.name` selects the estimator. [Grouped studies](studies.md) compare candidates on the same data and split. A row can represent a cell, nucleus or summed sample.

| Name | What it is |
|---|---|
| `cnn` | The network from the paper |
| `gene_cnn` | A CNN that convolves along the gene axis |
| `mlp` | A fully connected network |
| `gated_mlp` | An MLP with a gated linear unit on the first hidden layer |
| `ridge` | L2 regularization for classification or regression |
| `lasso` | L1 regularization for sparse coefficients |
| `elastic_net` | Combine L1 and L2 regularization |
| `ordinal` | Fit cumulative thresholds for ordered numeric age classes |
| `linear` | Ordinary least squares for regression |
| `logistic` | Logistic classification or the original name for ordinary least squares in regression |
| `random_forest` | Random forest |
| `xgboost` | Gradient-boosted trees (needs the `xgboost` extra) |

`model.task` is `classification` (the default; one class per age) or
`regression` (age as a number).

## Ordinary linear regression

To predict a numeric age with no penalty, set `task="regression"` and
`models=["linear"]` in a grouped study. Older studies may use
`models=["logistic"]` with the same regression task. Both names select
scikit-learn's `LinearRegression`. The classifier settings have no effect
on that fit. For compatibility, `models="all"` keeps the original name and
fits ordinary least squares once.

With more genes than independent training samples, many sets of coefficients
can fit the same ages. Compare with [ridge on the same donors](studies.md#compare-fixed-models)
before interpreting individual gene weights.

## `cnn`

Blocks of convolution, batch normalisation, ReLU and max pooling, then dense
layers with dropout. The default is a single block of 32 filters and one
128-unit dense layer. The `--preset timeflies` option selects the three-block
configuration from the archived implementation.

Each nucleus enters the first convolution as a sequence of length one with
genes as channels. A kernel of width three therefore sees real data only at
its centre tap, and the block computes a weighted sum over all genes at once:
gene order carries no information, and shuffling the genes
(`genes.shuffle: true`) leaves the result unchanged up to initialisation.
The `CNN` docstring describes the tensor layout in the archived implementation.

Choose a capacity through `cs.cnn_settings`. The presets use 16 filters for `small`, 32 then 64 for `medium`, and 32, 64 then 128 for `large` and `timeflies`. The last two share the archived three-block configuration. Only `cs.train(..., preset="timeflies")` applies the paper training schedule and split. A study retains its own folds.

```python
import clocksmith as cs

settings = cs.cnn_settings(
    filters=[16, 32, 64], dense=[64, 16], activation="gelu", kernel=3, dropout=0.2
)
settings.update({"training.epochs": 20, "training.patience": 4})
```

Pass `settings` to `cs.train` or merge the dictionary into a named CNN study variant. The low-level configuration also exposes per-block strides, kernel sizes, padding and pooling.

To test how much the filter count matters, [compare narrow and wide networks](studies.md#compare-fixed-models) with the same training, validation and test animals.

## `gene_cnn`

The other reading of "1D CNN": one input channel, with filters that slide
along the genes and are shared between neighbours. Its result depends on gene
order. With genes in an arbitrary order it is a control for `cnn`; with genes
sorted by genomic position it asks whether chromosomal neighbourhood carries
signal. It was not used in the paper.

## Dense and gated networks

Use `model="mlp"` for a dense baseline. For `model="gated_mlp"`, the first
projection produces two equally sized vectors. A sigmoid of the second vector
weights the first, element by element. With `mlp.hidden_layers=[512, 256, 128]`
the gate outputs 256 features. The remaining layers have 256 and 128 units.
The projection width must be even. The activation setting applies to the
remaining hidden layers. Dropout follows the gate and each later hidden layer.

```python
models = {
    "dense": {"model.name": "mlp", "mlp.hidden_layers": [128, 64]},
    "gated": {"model.name": "gated_mlp", "mlp.hidden_layers": [128, 64]},
}
queue = cs.plan(study, models=models, folds=4, seeds=[42, 11], output="results/dense")
```

Equal projection widths keep the input parameter counts comparable. The gate
halves the next layer's input width, so total parameter counts differ.
These gates act on learned features and cannot be read as per-gene scores.

## Training the neural models

The `training` section sets epochs, batch size, learning rate, the early
stopping patience and the share of training nuclei used for validation.
Training stops when the validation loss has not improved for `patience`
epochs and keeps the weights from the best epoch. Runs are seeded.

## Classical models

The `logistic`, `random_forest` and `xgboost` sections are passed straight to
the estimator's constructor, so any argument the library accepts can be set
there.

## Test features from a frozen encoder

An encoder can represent a cell by a vector of numbers. To see whether those numbers help predict age, compare them to RNA counts on the same animals. [Independent evaluations of single-cell foundation models](https://link.springer.com/article/10.1186/s13059-025-03574-x) make simple baselines especially useful.

```python
import pandas as pd
import clocksmith as cs

study = cs.prepare(
    "cells.h5ad", age="age", sample="animal", units="months",
    preprocessing="raw", layer="X",
)
vectors = pd.read_csv("vectors.csv", index_col="cell_id")
bench = cs.embedding_benchmark(
    study, {"encoder": vectors},
    provenance={"encoder": "Study encoder v1, trained on cohort A, mean of last layer"},
    task="regression", folds=3, output="results/features",
)
print(bench.scores)
```

Use exactly one row per retained cell and keep the original IDs. Generate the embeddings separately with a frozen model that did not see your evaluation data. Record the encoder version, training cohorts, input transformation and extraction layer. Clocksmith checks alignment and finite values. It cannot verify the encoder’s training history.

Each animal contributes one mean embedding. The RNA comparator sums counts, scales each sample to 10,000 and applies `log1p`. A second comparator uses the log-transformed mean counts per cell and cell count. All representations share the same grouped splits, with scaling learned on training samples only. The fixed models use ridge regression or logistic classification. No hyperparameters are selected on validation or test animals.

Open `scores.csv` for the paired comparison, `predictions.csv` for one test prediction per sample and method, and `inputs.json` for splits, input hashes and encoder details. Keep the sample IDs private. For a fully simulated example, run `validate-a-clock.ipynb`.
