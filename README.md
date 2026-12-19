# Bayesian Structure Learning and Predictive Uncertainty in Heart Disease Prediction

This project looks at a simple question: if several Bayesian networks fit the same small clinical dataset, does averaging their predictions give more reliable probabilities than picking one network?

The experiment uses the Cleveland subset of the [UCI Heart Disease Dataset](https://archive.ics.uci.edu/dataset/45/heart+disease). It contains 303 observations and 13 features. The original disease label is converted to 0 for absence and 1 for presence. The raw data is downloaded separately and is not included in this repository.

## What is compared

- Logistic regression and random forest provide standard tabular baselines.
- Hill climbing learns one Bayesian network per training fold using BIC and another using BDeu.
- For each score, a second model averages probabilities from 100 networks learned from bootstrap samples of the training fold.
- The same held-out rows are used to compare discrimination (ROC AUC) and probability quality (Brier score and log loss). Calibration curves show how predicted probabilities compare with observed frequencies.

## Results

Averaging improved Brier score and log loss over the matching single network under both BIC and BDeu. Logistic regression had the lowest Brier score (0.1134), while the BIC ensemble had the lowest Brier score of the Bayesian network models (0.1165). Higher disagreement also coincided with higher prediction error. These findings come from one internal cross-validation run.

## Reading the results

The edge heatmaps show how often the bootstrap procedure selected a directed edge. That is a measure of stability under resampling, not a probability that the relationship is causal. The disagreement plots use the standard deviation of predicted probabilities across networks for each held-out observation. This measures sensitivity to refitting on different bootstrap samples; it is not a clinical confidence interval.

See the [short research report](REPORT.md) for the outcome, figures and limitations. This is a retrospective research example and is not for clinical use.

## Data attribution

Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1988). *Heart Disease* [Dataset]. UCI Machine Learning Repository. [doi:10.24432/C52P4X](https://doi.org/10.24432/C52P4X).

## Getting started

Python 3.12 was used for the published run.

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python experiment.py
python plots.py
```

The first command that runs the experiment downloads Cleveland data to `data/cleveland.csv` if it is not already there. Use `--data` to point at a copy you have downloaded yourself. The default run uses five folds, 100 resamples per score per fold, and seed 42. To check the pipeline without running the full experiment, use `python experiment.py --folds 2 --bootstrap 3 --out local-only/smoke`.

The published figures and aggregate tables are in `results/`. No patient records, individual predictions or model checkpoints are committed.

### Include TabPFN

The optional baseline is the original **TabPFN v1** in CPU mode, using four ensemble configurations. The adapter downloads the matching official checkpoint and checks its SHA-256 digest. It runs locally and does not send patient data to a prediction service.

On Linux, install the CPU build of PyTorch first to avoid downloading GPU dependencies:

```bash
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt -r requirements-tabpfn.txt
PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python experiment.py --jobs 6 --tabpfn
python plots.py
```

The final run used the environment settings above to keep graph tie-breaking stable and to limit numerical-library threads. On PowerShell, set those variables with `$env:PYTHONHASHSEED="0"`, `$env:OPENBLAS_NUM_THREADS="1"` and `$env:OMP_NUM_THREADS="1"` before running the Python command. Reduce `--jobs` on a smaller machine.
