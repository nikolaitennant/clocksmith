# Configuration

A run is described by one configuration, built in layers. Later layers win:

1. the packaged defaults;
2. your file: `./clocksmith.yaml` if it exists, or the one given with `-c`;
3. a preset, if you name one with `--preset`;
4. `-s KEY=VALUE` settings on the command line.

```bash
clocksmith init                         # write clocksmith.yaml to edit
clocksmith train cells.h5ad -s model.name=mlp -s training.epochs=20
clocksmith train cells.h5ad --preset timeflies -s seed=11
```

A file only needs the keys it changes. A misspelt key, or a value of the
wrong kind, is an error that names the key; nothing falls back to a default
without saying so.

From Python the same layers are arguments:

```python
config = clocksmith.load_config("my.yaml", overrides={"seed": 11}, preset="timeflies")
clocksmith.train(config)

# or, for the common settings, directly:
clocksmith.train("cells.h5ad", preset="timeflies", seed=11, sex="male")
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

This is the file `clocksmith init` writes.

```{literalinclude} ../../src/clocksmith/default.yaml
:language: yaml
```
