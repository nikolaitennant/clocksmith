# Configuration

| Goal | Command | Settings |
|---|---|---|
| Test on unseen donors across several folds | `clocksmith study study.yaml` | The study file you supply |
| Fit one model on one split | `clocksmith train cells.h5ad` | `clocksmith.yaml` in the working directory if present, or a file supplied with `-c` |

## A grouped study

Recreate the [quick start](../quickstart.md) in an empty directory.
First save the simulated counts for 18 animals.

```bash
python -c "import clocksmith as cs; cs.datasets.synthetic().write_h5ad('animals.h5ad')"
```

Save this as `study.yaml` alongside `animals.h5ad`. Relative paths in the
file start from the folder containing the YAML.

```yaml
data: animals.h5ad
prepare:
  age: age
  sample: animal
  units: months
  layer: X
bulk: {}
benchmark:
  models: [ridge]
  task: regression
  folds: 3
  device: cpu
  output: results/animals
```

`bulk: {}` sums raw counts per animal. Omit that line to train on individual
cells while keeping each animal together in the [folds](studies.md#compare-candidates-fairly).

```bash
clocksmith study study.yaml --review
clocksmith study study.yaml --dry-run
clocksmith study study.yaml
```

The first command writes `results/animals/review.html`. The second previews
three fits. The last fits the models and writes `results/animals/index.html`.
Compare the ridge error with sequencing depth alone. For [your own data](your-data.md),
change the input path, column names, units and count layer, and choose a new
output folder.

## A single run

`clocksmith init` writes the defaults for single runs. Later settings override
earlier ones in this order.

1. Packaged defaults
2. `./clocksmith.yaml` if present, or the file given with `-c`
3. A preset chosen with `--preset`
4. Command-line overrides supplied with `-s KEY=VALUE`

```bash
clocksmith init                         # write clocksmith.yaml to edit
clocksmith train cells.h5ad -s model.name=mlp -s training.epochs=20
clocksmith train cells.h5ad --preset timeflies -s seed=11 -s data.name=cells-paper
```

Include only the keys you want to change. In Python, pass the file, preset
and overrides to `load_config`.

```python
import clocksmith

config = clocksmith.load_config(
    "clocksmith.yaml", overrides={"seed": 11, "data.name": "cells-paper"}, preset="timeflies"
)
clocksmith.train("cells.h5ad", config=config)
```

## Presets

`timeflies`
: The Clocksmith recipe for the TimeFlies comparison uses three
  convolution blocks of 32, 64 and 128 filters, dense layers of 128 and 64
  units, batches of 250 and at most 15 epochs with a patience of 3.
  The preset holds out 10% for testing and reserves one ninth of the rest
  for validation, giving the 80/10/10 proportions described in Methods.
  Rounding, filters and whole-library splits can change the final counts.
  The five-seed comparison uses 42, 11, 1, 100 and 999.

Use a new dataset name if you already have a split. For example,
`clocksmith train atlas.h5ad --preset timeflies -s data.name=atlas-paper`
creates a separate set of results. To choose the same split ahead of time,
use `clocksmith setup atlas.h5ad --preset timeflies -s data.name=atlas-paper`.

## Every option

These are the single-run settings written by `clocksmith init`.

```{literalinclude} ../../src/clocksmith/default.yaml
:language: yaml
```
