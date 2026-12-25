# Do the gene trends repeat?

A clock may predict an animal's age accurately even when the genes it uses change differently in another study. Test each claim separately. Use [external validation](transfer.md) for the age predictions. Use this workflow for changes in RNA abundance. The last exercise in `validate-a-clock.ipynb` runs the comparison on two sets of simulated animals.

## Choose the samples

Start with raw counts from one study. Identify the independent animal, donor or pool. Keep cells from one sample together. Review library provenance before assuming different libraries represent different animals. A single RNA profile per pool also works. In that case leave `min_cells=1`.

If three libraries came from the same mouse at the same age, use `sample="mouse_id"` in `prepare` to pool its counts. Otherwise that mouse could get three votes in the age mean. After filtering, `age_trajectory` checks that each known subject belongs to only one retained sample. It recognises `animal`, `donor`, `mouse`, `patient` and `subject`, with or without `_id`, regardless of case. For other names, specify the subject column yourself. Without reliable subject IDs, the software cannot verify independence.

For repeated observations of the same subject at different ages, use a longitudinal analysis. Pooling across ages would lose the change you want to measure.

```python
import clocksmith as cs

def cohort(seed, prefix):
    cells = cs.datasets.synthetic(seed=seed)
    cells.obs["animal"] = prefix + cells.obs["animal"]
    return cs.prepare(
        cells, age="age", sample="animal", units="months", preprocessing="raw"
    )

original = cohort(9, "first-")
source = cs.age_trajectory(original)
source.samples.head()
```

For your own data you can select a cell type, sex and age window explicitly. Set `gene_id` to a column of stable IDs in `.var` when gene names differ across studies. Keep the same annotation release or document the crosswalk. Exact matches only. A duplicated ID is ambiguous even when one row is always zero.

```python
# Example for an annotated study with the specified labels
neurons = cs.age_trajectory(
    study, subset={"cell_type": "neuron", "sex": "F"},
    ages=[3, 12, 24], gene_id="ensembl_id", min_cells=30,
)
```

Read `source.warnings` and `source.settings`. The original study checks are retained. The selected data are checked again for batch separation and ages with only one sample. A sample with conflicting age or sex labels needs review before subsetting. Use the [marker checks](checks.md) only for a specific expectation justified by the organism and assay. A signal in an unexpected group warrants review of mapping and sample labels. It cannot determine a sample's sex on its own.

Clocksmith sums counts within each retained sample. The denominator includes all input genes before mapping or selection. Each sample contributes one log₂(1 + counts per million) value per gene. Means give equal weight to samples at each age. The dense table is samples by genes. Keep the full gene set when creating the trajectories, even if you only plan to check ten genes.

## Choose genes before opening the second study

A published list can be passed directly. For a new comparison you can supply gene-indexed scores, importance CSVs or directories with saved gene importances. The example below uses a fitted ridge model. In the notebook a second method uses two random forests.

```python
from sklearn.linear_model import Ridge
import pandas as pd

x = source.expression
fit = Ridge().fit(x, source.samples.age)
importance = pd.Series(abs(fit.coef_), index=x.columns)
choices = cs.rank_gene_panels(source, {"ridge": {"fit": importance}}, top=8)
choices.panels
```

For multiple SHAP runs use a mapping such as `{"SHAP": {"seed1": run_a, "seed2": run_b}}`. Use the same background and probe cells across seeds. Supply nonnegative importances, taking absolute values before averaging across outputs.

The comparison includes genes detected at either source endpoint and present in every ranking. The `absolute_change` panel uses the largest absolute differences in mean expression between the first and last source ages. Tied genes share their average rank. Each method's consensus uses the mean rank over fits. Choose a cutoff that keeps ties together in each fit and in the consensus. See `choices.stability` for the number of times a gene reached the top list.

Record the lists, sample definition, age windows, minimum coverage and planned checks before inspecting the target. A change after inspection makes the new comparison exploratory. A fresh cohort is needed for confirmation.

## Test the fixed lists

```python
target = cs.age_trajectory(cohort(23, "second-"))
result = cs.replicate_genes(
    source, target, choices, min_coverage=0.8, output="results/gene-replication"
)
result.summary

# A fixed external list works without a model or a ranking file.
fixed = cs.replicate_genes(source, target, {"study genes": ["gene-1", "gene-5"]})
target.leave_one_out(["gene-1", "gene-5"])
```

Open `index.html` in a browser. Select a gene and look for early increases followed by late decreases. Use the same units in both studies. Different age ranges generate a warning. Request exact ages to analyze a shorter window. An absent age stops the comparison.

Suppose you select ten genes with each method. Six changes agree on each list. The first assay measures only those six genes. The second measures all ten and the other four changes disagree. The measured agreement is 100% versus 60%, yet both lists earn six points out of ten. The four missing measurements leave the first comparison uncertain.

- **Points** (`agreement_points`) sum the scores across the original selection. Compare the points with `selected`. Unmeasured genes earn no points and count as neither matches nor contradictions.
- **Coverage** is the number of uniquely mapped genes detected at one or both endpoints in each study divided by the number selected. Missing genes stay on the list. Low coverage is flagged even if the measured genes agree.
- **Agreement** is the mean score over measured genes. Matching directions score one, opposite directions zero and ties half. Differences up to 1e-12 on the log₂(1 + CPM) scale count as numerical ties when ranking ages, comparing endpoints and omitting samples. Larger differences can still be biologically small. Inspect the actual effects.
- **Signed rho** uses the Spearman correlation between age and the mean target expression at each age, oriented by the source endpoint change. A constant series or a zero source change scores zero. Genes seen only at intermediate target ages may contribute here. Check `series_measured`. With only two ages this score provides no additional trajectory evidence.
- **Omissions** keep the original gene set and endpoints fixed. A missing result means that dropping one sample removed an endpoint. Omitting an intermediate sample cannot change the endpoint contrast. The flag `reversal` records increases and decreases between age means, even small ones.

The influence files give each gene’s endpoint difference after individual omissions. The report writes the study settings, individual scores, comparisons and supporting tables beside the HTML. Review sample IDs, labels and annotations before sharing. Confidence in a biological conclusion depends on replication across independent samples, comparable tissues, assay coverage and control of batch effects.

## Compare pooling on the same animals

```python
pooling = cs.pooling_benchmark(
    original, folds=3, seeds=[1, 2], max_cells=20, equal_cells=True,
    device="cpu", output="results/pooling",
)
pooling.scores
```

This separate prediction experiment compares summed counts, mean pooling and learned attention on the same held-out animals. By default `max_cells` is a cap. With `equal_cells=True`, every sample must have at least that many cells. Review the smallest samples before setting a budget. The selection file records per-sample counts, training features, fold membership and seeds.
