# Data

## What a dataset needs

- One [AnnData](https://anndata.readthedocs.io/) (`.h5ad`) file, kept
  wherever you like. Pass its path to `train`, or set `data.file`.
- Raw counts in `.X`, or in a layer named by `data.layer` (for example
  `counts`, when `.X` holds normalised values). Dense or sparse: sparse
  matrices stay sparse, and batches are densified one at a time in training.
- The column to predict in `.obs` (`data.target`, `age` by default). Classes
  that are numbers are ordered as numbers: 5, 30, 50, 70.
- Unique cell names (`.obs_names`), since the held-out cells are recorded by
  name.

clocksmith never writes into or beside your data. Everything it produces goes
in the dataset's results folder, `results/<file name>/`, described in
[](results.md). `data.name` changes the folder's name, and must be set when
the cells are passed in memory rather than as a file.

## Choosing the expression matrix

For single-run training, `data.layer` selects the matrix. A saved layer
name carries over to `predict`, `evaluate` and `acceleration`. If the query
uses a different name, supply `--layer` on the command line or `layer=`
in Python. Set `layer="X"` to use the main matrix. When there are several
possible sources and the run does not specify one, choose explicitly.
Rename a literal layer called `X` or a `raw` layer that conflicts with
`.raw` before selecting it.

## Choosing cells

| Setting | Shortcut | Effect |
|---|---|---|
| `data.sex` | `sex=` | `male` or `female` only (case is ignored) |
| `data.include_mixed_sex` | | defaults to `true`. Set to `false` to exclude cells labelled `mix` |
| `data.cell_type` | `cell_type=` | one value of `data.cell_type_column` |
| `data.where` | `where=` | any other filter, e.g. `{"dataset": ["AFCA"], "age": [30, 50, 70]}` |
| `data.max_cells` | | subsample the training cells |

Filters apply to training and evaluation alike, except `max_cells`, which
only thins the training set. They are part of a run's name
(`age-males-cnn-...`), and `best` compares only runs on the same cells.

## Which cells are held out

The first time a model is trained on a dataset, clocksmith sets aside
5,000 cells for evaluation by default. Set `holdout.n_cells` to a positive
integer for a fixed count or a fraction such as `0.1` for a tenth of the
dataset. Fractions are rounded to the nearest cell before any run-specific
filters. The selected names go into `split.json`.
The cells are balanced on `holdout.stratify_by`, which is
the target unless you name other columns. Every later run on the dataset is
scored on the same cells and never trains on them, whatever its filters.
To try a different split, give the dataset a new `data.name` so that the
previous runs retain their test set. `clocksmith setup --force` replaces the
existing split. Models fitted to the previous split cannot be rescored on
its replacement. Clocksmith stops if the grouping settings differ or a
group crosses the saved boundary. Keep each split in its own results folder.

**Holding out whole libraries.** With `holdout.group_by`, every cell of a
library (or animal, or donor) lands on one side of the split, so a model is
tested on libraries it has never seen:

```yaml
holdout:
  n_cells: 30000
  stratify_by: [age, sex]
  group_by: library
  group_pattern: '^[ACGTN]+-[0-9a-f]+_+(.+)$'   # only if .obs has no such column
```

`group_pattern` is a regular expression applied to each cell name; whatever
its first parenthesised part matches becomes the group. The Fly Cell Atlas
names cells `<barcode>-<run>_<library>`, which the pattern above takes apart.
Because groups are never divided, `n_cells` is a target, and the log says
how many cells it came to.

**Training on some values of a column and testing on others**, for example
controls against a disease model:

```yaml
data:
  split:
    method: column
    column: genotype
    train: [control]
    test: [ab42]
```

Within the training cells, `training.validation_fraction` are set aside for
early stopping, for choosing `best` and for hyperparameter search. The
held-out cells are never used for any of these.

## Gene filters

The `genes` section drops or keeps genes before training: sex-linked genes,
autosomal genes, lncRNAs, the N most variable. Filters that refer to
chromosomes read the files named by `genes.sex_genes` and
`genes.autosomal_genes`, one gene name per line. A filter whose list is
missing is an error, not a silent skip.

Anything learned from the data (which genes are most variable, scaling
statistics, the class order) is fitted on training cells only and stored in
the run's `preprocessor.json`. Variable genes are selected from the counts
used for training. With `data.batch_corrected: true`, selection uses the
already normalised `scvi_normalized` layer and applies only the log transform
before ranking genes.
