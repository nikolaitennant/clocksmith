# Checking what a clock has learned

A classifier uses whatever separates the classes, and in single-nucleus data
that is not always biology. If every nucleus of one age was sequenced in one
run, the run identifies the age, and no amount of held-out accuracy will tell
you so. This page lists the checks clocksmith provides, in the order to run
them.

## If you ran a grouped study

Open the study's `index.html`. Check `splits.csv` to see which donors
were held out, `samples.csv` for individual errors and `controls.csv`
for the predictor named `depth`. The [quick start](../quickstart.md)
shows how to interpret that comparison. When libraries share a donor,
keep them together with `sample="donor_id"` in `cs.prepare`.

The commands below cover data checks and individual training runs.

## 1. Look for confounders

```bash
clocksmith check cells.h5ad --sample library --batch dataset --group-by genotype sex
```

This reads the selected cells without choosing a holdout, fitting a model
or changing the data. It checks the counts matrix for fractional, negative
or non-finite entries and cells with no counts. A warning about fractional
values can be expected after some corrections. Check which matrix you intend
to use before proceeding.

By default the check scans nonempty expression profiles for exact repeats.
Some repeats can be biological. Inspect barcodes and sample labels before
removing cells. Duplicate cell or gene identifiers block splitting. Use
`--quick` to omit the profile scan, `--json qc.json` for an audit record
and `--strict` to exit with an error on any warning.

If a threshold is justified for the experiment, save the selection alongside
the filtered copy. These example thresholds remove empty cells.

```python
import clocksmith

clean, audit = clocksmith.qc_cells("cells.h5ad", min_counts=1, min_genes=1)
audit.to_csv("cell-qc.csv")
clean.write_h5ad("cells-filtered.h5ad")
```

Set `layer="counts"` when raw counts are in that layer. It stays there in
the copy, so set `data.layer` accordingly for training. Check whether the
fraction of excluded cells varies by age, sample or batch.

The batch check identifies target values whose batches contain no other
target value. For example, if only one study contains day 5 and all its
cells come from day 5, study and age cannot be separated at that age.
The batch column defaults to `batch_correction.batch_column` if present.

`--sample` names the experimental unit. For a numeric target, each sample
contributes its median total count and its target value. The report gives
Pearson's correlation when at least three samples have a single target each
and both variables vary. An absolute correlation of 0.7 or more triggers a
warning. This threshold is a screening rule, not a significance test.
`--group-by` adds columns to the target when counting independent samples
per group. Groups with only one sample cannot give an estimate of variation
between samples. Choose the sample identifier carefully. Two libraries
from one animal need not be independent.

By default the sample checks use `holdout.group_by`, including IDs extracted
with `holdout.group_pattern`. Without a sample identifier they are skipped.
To flag expression that is unexpected in your particular study, supply
one or more explicit expectations. For example, on the fly atlas you can run

```bash
clocksmith check atlas.h5ad --expect-zero sex female Ppr-Y --expect-zero sex female WDY
```

Positive counts tell you which cells to investigate. The check cannot
establish whether a mapping issue, contamination or a label error caused them.

In Python, `clocksmith.check(cells, sample="library", batch="dataset")`
returns a report with `depth_r` and `warnings`. Pass a `Config` to use
specific filters or a counts layer. Training repeats the count and batch
checks on the training rows alone and checks replication and depth when
`holdout.group_by` is configured.

For figures and a broader survey of categorical columns, use

```bash
clocksmith eda
```

The report goes through the categorical `.obs` columns and reports, for
each, how well it predicts the target on its own (`purity`) and which target
values share none of its levels with any other (`isolates`). A column that
isolates a class is a warning: the model can recognise that class from
technical differences between the column's groups, and the data cannot tell
those from a real signal.

`confounders.csv` has the table; `report.html` also shows sequencing depth
per class, since depth differences are the commonest technical giveaway.

### Do the sites cover comparable ages?

**On the development branch after 0.4.1**, check this before fitting a clock.
Choose a meaningful age difference and age bands in the units of your study.
Use a sample table or `cells.obs` with globally unique donor IDs. Each donor
counts once, however many rows it supplied.

```python
import pandas as pd
import clocksmith as cs

donors = pd.DataFrame({
    "donor": list("abcdef"),
    "site": ["A", "A", "B", "B", "C", "A"],
    "age": [10, 19, 10, 20, 21, 40],
})
overlap = cs.age_overlap(
    donors, age="age", sample="donor", by="site", max_gap=2, cuts=[20, 40],
)
print(overlap)
```

Of the two donors under 20 at site A, only one has a donor within two years
at **every** other site. The 19-year-old has peers aged 20 and 21. The
10-year-old has a peer at B but none at C. For this row, `samples` is 2,
`with_peers` is 1 and `fraction` is 0.5. A band with no donors has an
undefined fraction. A donor exactly on a cut starts the next band.

The search includes both ends of the gap and crosses band boundaries.
The default gap of zero requires equal ages. A single peer may count for
many donors. Check the counts as well as the fractions. A site absent from
the input cannot be checked, and overlap alone cannot rule out site effects.
After scoring, [check errors by age and site](transfer.md#does-the-clock-recognise-the-site).

## 2. Compare against predictors that know no biology

Single-run evaluation writes baselines into `metrics.json` (see
[](evaluation.md)). The one to watch is `sequencing_depth`. If a model that
sees only total counts and genes detected beats the majority-class baseline
by a wide margin, depth is doing part of the work, and the clock's own score
has to be read against it.

## 3. Take the confounder out and see what is left

Train within one level of the suspect column:

```bash
clocksmith train -s "data.where={dataset: [AFCA]}"
```

and score the levels separately:

```bash
clocksmith train -s "evaluation.group_by=[dataset, sex]"
```

A clock that is learning age should keep most of its accuracy within a
level. Large gaps between groups in `metrics_by_group.csv` show where it does
not.

## 4. Test on libraries the model has not seen

With a random holdout, the evaluation nuclei come from the same libraries
(and the same animals) as the training nuclei, so a model can score well by
recognising libraries. Choose the independent unit for the question.
Use `group_by: donor_id` to test new donors. For a test of unseen libraries
where the same animal does not contribute to multiple libraries, use

```yaml
holdout:
  stratify_by: [age, sex]
  group_by: library
```

See [](data.md) for the details. Compare several library draws with a random
holdout. The difference can reflect library effects, class composition,
training set size or variation between animals.

## 5. Correct for batch, with care

```bash
clocksmith batch-correct
clocksmith train -s data.batch_corrected=true
```

An [scVI](https://scvi-tools.org/) model is fitted on training nuclei and then applied to validation and evaluation nuclei without refitting. The default [portable transform](transfer.md) decodes each latent mean under every training batch and averages those profiles. This can reduce technical differences. Verify residual effects after correction.

If the youngest animals all come from a different study than the older ones, age and study cannot be separated at that contrast. Adjustment may remove biology or retain technical signal. Compare raw and corrected results on the very same held-out samples as a sensitivity analysis. Neither score bounds biological accuracy. Seek overlapping ages across batches or a new cohort before making a stronger claim.
