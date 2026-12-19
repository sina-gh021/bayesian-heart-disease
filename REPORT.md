# Bayesian Structure Learning and Predictive Uncertainty in Heart Disease Prediction

## Research question

Does averaging over several plausible Bayesian network structures improve held-out probability estimates compared with selecting a single structure?

## Data and experiment

The Cleveland dataset has 303 rows and 13 predictors. There are 139 positive outcomes (45.9%) after mapping the original values 1 through 4 to disease present. Four records have missing values for `ca` and two for `thal`. No rows are dropped. This is a small historical diagnosis dataset, not a prospective cohort for predicting future disease.

All models are evaluated on the same five shuffled, stratified folds (seed 42). Preprocessing is fitted within each training fold. Continuous missing values are filled with the training median; categorical missing values use the training mode. Logistic regression and random forest use one-hot encoding for categorical predictors; logistic regression also scales continuous predictors. The original TabPFN v1 baseline runs locally on the imputed feature matrix. For Bayesian networks, the five continuous predictors are binned using training-fold tertiles. The held-out data is transformed using those same boundaries.

For each fold, pgmpy hill climbing learns a single directed acyclic graph with BIC and another with BDeu. Each node can have at most two parents. For each score, the same 100 bootstrap samples are used to search for alternative graphs. The conditional probabilities of each graph are then estimated on the original training fold with the same smoothing (equivalent sample size 5). This keeps the data used for probability estimation fixed: variation across bootstrap predictions comes from changes to the graph. The ensemble weights each sampled graph equally; these are not posterior probabilities over graphs.

The main comparison is each ensemble against its matching single-graph model. ROC AUC measures ranking, while Brier score and log loss score the probabilities directly. The calibration plot compares mean predicted probability with the observed fraction of positives in five approximately equal-count bins. Graph visualisations use fold 1, selected in advance; edge frequencies pool the bootstrap fits across folds. The disagreement analysis groups held-out predictions into four bins by their across-network standard deviation and computes the mean absolute probability error and the fraction misclassified at a threshold of 0.5. These are descriptive comparisons, not significance tests.

## Results

These are pooled out-of-fold scores on all 303 rows. Higher ROC AUC is better; lower Brier score and log loss are better. Time is the summed fit-and-predict time across folds. For an ensemble it sums the time of each member, so it is not the elapsed time of the parallel run. Setup and checkpoint downloads are excluded.

| Model | ROC AUC | Brier | Log loss | Time (s) |
| --- | ---: | ---: | ---: | ---: |
| Logistic regression | 0.9145 | 0.1134 | 0.3643 | 0.05 |
| Random forest | 0.9152 | 0.1205 | 0.3841 | 1.24 |
| TabPFN v1 | 0.9060 | 0.1185 | 0.3832 | 5.43 |
| BIC single | 0.8960 | 0.1326 | 0.4475 | 0.20 |
| BIC bootstrap | 0.9092 | 0.1165 | 0.3802 | 18.24 |
| BDeu single | 0.9001 | 0.1267 | 0.4254 | 0.18 |
| BDeu bootstrap | 0.9079 | 0.1171 | 0.3810 | 22.52 |

Averaging helped both Bayesian network models in this experiment. Brier score dropped from 0.1326 to 0.1165 with BIC, and from 0.1267 to 0.1171 with BDeu. It dropped in every fold for both scores. Log loss also fell and pooled ROC AUC rose for both. The improvement cost more computation, and neither ensemble beat logistic regression on Brier score or log loss. Random forest had the highest pooled AUC, by less than 0.001 over logistic regression.

![Calibration for the seven models](results/calibration.png)

Two examples of stable directed edges were disease → `ca` (86.6% BIC, 74.0% BDeu) and disease → `cp` (68.8% BIC, 83.8% BDeu). The arrows represent a factorisation learned from this dataset, not a causal conclusion.

[Learned networks](results/bayesian_networks.png) · [Edge stability heatmaps](results/edge_stability.png) · [Model comparison](results/model_comparison.png)

Mean absolute probability error rose from 0.055 to 0.413 between the lowest and highest disagreement quartiles for BIC, and from 0.058 to 0.415 for BDeu. The corresponding 0.5-threshold error rates went from 3.9% to 32.9% and from 3.9% to 27.6%. Disagreement was associated with harder cases in this split. It could also be picking up predictions near 0.5; this analysis does not show that disagreement adds information beyond the model's own confidence.

![Prediction error by disagreement quartile](results/predictive_disagreement.png)

## Limitations

This is internal cross-validation on one small historical dataset. It does not establish external calibration, clinical usefulness or performance on future patients. Binning can hide detail, hill climbing finds local optima, and different directed graphs can represent the same statistical dependencies. The ensemble spread does not quantify all sources of uncertainty, and the binned comparison is descriptive. External validation and comparison with a simple confidence measure such as distance from 0.5 would be useful next checks.

## References

- Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1988). [Heart Disease](https://doi.org/10.24432/C52P4X). UCI Machine Learning Repository.
- Friedman, N., Goldszmidt, M., & Wyner, A. J. (1999). [Data Analysis with Bayesian Networks: A Bootstrap Approach](https://cris.huji.ac.il/en/publications/data-analysis-with-bayesian-networks-a-bootstrap-approach/). UAI, 196–205.
- pgmpy. [Structure scoring documentation](https://pgmpy.org/api/structure_score.html).
- Hollmann, N. et al. (2023). [TabPFN: A Transformer That Solves Small Tabular Classification Problems in a Second](https://arxiv.org/abs/2207.01848). ICLR.
