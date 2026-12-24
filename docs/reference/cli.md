# Command line

Run `clocksmith` to see the commands or `clocksmith demo` to fit a clock on
simulated animals. Open `results/demo/index.html` for the report. Choose a
different directory with `clocksmith demo --output results/first-study`.
Add `--verbose` to see individual fits and warnings.

For your own data, try `clocksmith inspect cells.h5ad` before fitting.

For grouped plans see [the study commands](../guide/studies.md#reproduce-and-share). The `study` command reads its own YAML, and `catalog`, `inspect` and `transfer` work directly with their arguments.

Single-run commands read `./clocksmith.yaml` when it exists. `-c FILE` points at
another config, `-s KEY=VALUE` changes one setting, and `-v` logs progress.
Mistakes in a config or dataset are reported as one line starting with
`error:`, with exit status 1.

```{eval-rst}
.. argparse::
   :module: clocksmith.cli
   :func: build_parser
   :prog: clocksmith
```
