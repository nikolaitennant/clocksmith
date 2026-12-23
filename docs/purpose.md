# What can an aging clock tell us?

Suppose two mice are both 18 months old. A clock trained on RNA from other mice estimates their ages at 15 and 21 months. What would you do with that difference?

Start with the size of the error. If the clock routinely misses by six months at this age, the gap may be ordinary prediction error. Even a precise clock could be responding to a difference in how the two samples were processed. Here is how to decide what to investigate next.

## Can the clock predict age in a new animal?

Each mouse contributes thousands of cells. A test that holds out cells from a familiar mouse asks a different question from one that holds out the entire mouse. If you want to use the clock on new animals, keep all the cells from each animal together.

In the [quick start](quickstart.md), 432 cells yield **one held-out prediction for each of 18 animals**. Look at the errors among animals closest to the age you care about. If the oldest animals are consistently underestimated, account for that bias before interpreting a low estimate.

[Choose the test unit](guide/studies.md#start-with-the-experimental-unit) · [Inspect predictions on another cohort](guide/transfer.md)

## Could a simpler measurement explain the score?

Imagine the young mice were sequenced in April and the old mice in June. A model could learn differences between sequencing runs. In the report, look under **Simple controls**. How well can you predict age from sequencing depth or batch alone?

If each age occurs in only one batch and each batch contains only one age, the data cannot separate age and batch effects. A useful next dataset would include multiple ages within each batch.

[Read the controls](guide/studies.md#check-what-explains-the-score) · [Check your data](guide/checks.md)

## Which genes deserve a closer look?

A high importance score tells you that a fitted model used a gene. To see what the model added, compare the genes it identified with a list selected by a simple change in expression between ages.

Choose both lists in the first study. In a second study, check how many genes were measured and which changed in the same direction. Look at genes unique to each list. If agreement depends on one animal, show that animal's influence alongside the result.

[Compare the gene lists](guide/replication.md) · [Check ranking stability](guide/studies.md#compare-gene-rankings-under-one-change-at-a-time)

### An example from TimeFlies

In [TimeFlies](timeflies.md), two long noncoding RNAs, *roX1* and *roX2*, helped distinguish age groups in fruit flies. Neither showed a clear linear relationship with age in the paper's expression analysis. The researchers then reduced the activity of CLAMP, a regulator of both RNAs, in adult neurons. Lifespan shortened in both sexes.

The model identified a lead. The [lifespan experiment](https://www.nature.com/articles/s41598-026-48613-0#Fig5) tested CLAMP. Because CLAMP regulates other genes too, the effect of either RNA on its own remains a separate question.

## Does the difference matter to the animal?

Return to the two mice. If you care about memory, measure memory in a larger group of mice of the same age. Ask whether the clock adds information beyond age, technical factors and simpler predictors in animals held out of the analysis. The RNA measurements and memory scores must refer to the same animals to test that individual-level question.

This last step needs an independent outcome. For example, [a study of the mouse brain](https://doi.org/10.1038/s43587-022-00335-4) trained separate models for chronological age and for the ability of neural stem cells to proliferate. Those are different targets, even when the same RNA data are used.

Clocksmith can help you assess the age predictions and the genes behind them. A change in predicted age alone cannot establish that an intervention improved function, extended life or changed the rate of aging.

[Evaluate an intervention](guide/studies.md#compare-an-intervention) · [Interpret differences in predicted age](guide/acceleration.md)
