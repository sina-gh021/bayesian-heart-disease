"""Compare Bayesian-network ensembles with standard classification baselines."""
import argparse
import logging
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import permutations
from pathlib import Path
from time import perf_counter
import urllib.request

import numpy as np
import pandas as pd
from pgmpy.estimators import HillClimbSearch, StructureScore
from scipy.special import gammaln
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

FEATURES = "age sex cp trestbps chol fbs restecg thalach exang oldpeak slope ca thal".split()
CONT = {"age", "trestbps", "chol", "thalach", "oldpeak"}
Y = "disease"
COLS = FEATURES + [Y]
URL = "https://archive.ics.uci.edu/static/public/45/data.csv"


def load_cleveland(path):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL, path)
    data = pd.read_csv(path, na_values="?")
    if list(data.columns) != FEATURES + ["num"]:
        data = pd.read_csv(path, names=FEATURES + ["num"], na_values="?")
    data = data.apply(pd.to_numeric, errors="raise")
    if len(data) != 303 or data["num"].isna().any() or not data["num"].between(0, 4).all():
        raise ValueError("Expected UCI Cleveland (303 records and outcome values 0–4)")
    return data[FEATURES].to_numpy(), (data["num"] > 0).astype(int).to_numpy()


def digitize(a, b):
    train = np.zeros_like(a, dtype=int)
    test = np.zeros_like(b, dtype=int)
    sizes = []
    for i, name in enumerate(FEATURES):
        if name in CONT:
            cuts = np.unique(np.quantile(a[:, i], [1 / 3, 2 / 3]))
            cuts = cuts[(cuts > a[:, i].min()) & (cuts < a[:, i].max())]
            train[:, i] = np.searchsorted(cuts, a[:, i], side="right")
            test[:, i] = np.searchsorted(cuts, b[:, i], side="right")
            sizes.append(len(cuts) + 1)
        else:
            levels, counts = np.unique(a[:, i], return_counts=True)
            mapping = {v: j for j, v in enumerate(levels)}
            fallback = counts.argmax()
            train[:, i] = [mapping[v] for v in a[:, i]]
            test[:, i] = [mapping.get(v, fallback) for v in b[:, i]]
            sizes.append(len(levels))
    return train, test, np.array(sizes + [2])


def count_table(values, sizes, node, parents):
    config = row_codes(values, sizes, parents)
    q = int(np.prod(sizes[list(parents)]))
    r = sizes[node]
    return np.bincount(config * r + values[:, node], minlength=q * r).reshape(q, r)


def row_codes(values, sizes, parents):
    code = np.zeros(len(values), dtype=int)
    for i in parents:
        code = code * sizes[i] + values[:, i]
    return code


class DiscreteScore(StructureScore):
    """Use cached discrete local scores over fixed training-fold state spaces."""

    def __init__(self, frame, sizes, criterion, ess):
        super().__init__(frame)
        self.values = frame.to_numpy()
        self.sizes, self.criterion, self.ess = sizes, criterion, ess
        self.indices = {name: i for i, name in enumerate(frame)}
        self.cached = lru_cache(maxsize=None)(self.score_table)

    def local_score(self, variable, parents):
        return self.cached(self.indices[variable], tuple(sorted(self.indices[p] for p in parents)))

    def score_table(self, node, parents):
        counts = count_table(self.values, self.sizes, node, parents)
        totals = counts.sum(axis=1)
        q, r = counts.shape
        if self.criterion == "BDeu":
            alpha = self.ess / q
            beta = alpha / r
            return float(np.sum(gammaln(alpha) - gammaln(totals + alpha)) +
                         np.sum(gammaln(counts + beta) - gammaln(beta)))
        nonzero = counts > 0
        terms = counts[nonzero] * (np.log(counts[nonzero]) -
                                    np.log(np.broadcast_to(totals[:, None], counts.shape)[nonzero]))
        return float(terms.sum() - 0.5 * np.log(len(self.values)) * q * (r - 1))


def network_job(task):
    values, test, sizes, criterion, seed, ess = task
    fit_values = values
    start = perf_counter()
    if seed is not None:
        rng = np.random.default_rng(seed)
        values = values[rng.integers(len(values), size=len(values))]
    frame = pd.DataFrame(values, columns=COLS)
    score = DiscreteScore(frame, sizes, criterion, ess)
    graph = HillClimbSearch(frame, use_cache=False).estimate(
        scoring_method=score, max_indegree=2, show_progress=False)
    ids = score.indices
    scores = []
    for candidate in (0, 1):
        expanded = np.column_stack([test, np.full(len(test), candidate)])
        logp = np.zeros(len(test))
        # Terms outside the target and its children cancel in the posterior.
        for name in [Y, *graph.successors(Y)]:
            node = ids[name]
            parents = tuple(sorted(ids[p] for p in graph.predecessors(name)))
            counts = count_table(fit_values, sizes, node, parents)
            smooth = counts + ess / counts.size
            cpds = smooth / smooth.sum(axis=1, keepdims=True)
            logp += np.log(cpds[row_codes(expanded, sizes, parents), expanded[:, node]])
        scores.append(logp)
    p = np.exp(scores[1] - np.logaddexp(*scores))
    return p, list(graph.edges()), perf_counter() - start


def binned(p, y, values, count, uncertainty):
    edges = np.unique(np.quantile(values, np.linspace(0, 1, count + 1)[1:-1]))
    assignments = np.searchsorted(edges, values, side="left")
    for i in np.unique(assignments):
        mask = assignments == i
        if uncertainty:
            yield dict(bin=int(i) + 1, n=int(mask.sum()), mean_std=values[mask].mean(),
                       error_rate=((p[mask] >= .5) != y[mask]).mean(),
                       mean_abs_error=np.abs(p[mask] - y[mask]).mean())
        else:
            yield dict(mean_predicted=p[mask].mean(), observed=y[mask].mean(), n=int(mask.sum()))


def main():
    logging.getLogger("pgmpy").setLevel(logging.WARNING)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data/cleveland.csv"))
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--bootstrap", type=int, default=100)
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tabpfn", action="store_true")
    args = p.parse_args()
    if args.folds < 2 or args.bootstrap < 2 or args.jobs < 1:
        p.error("Use at least 2 folds and bootstrap networks, and at least 1 worker.")
    x, y = load_cleveland(args.data)
    if args.tabpfn:
        from tabpfn_baseline import TABPFN_LABEL, make_tabpfn

    preds, times, uncertainty, edge_counts, single_rows = {}, {}, {}, {}, []
    fold_metrics = []

    def record(label, indices, scores, seconds):
        preds.setdefault(label, np.empty(len(y)))[indices] = scores
        times[label] = times.get(label, 0) + seconds
        obs = y[indices]
        fold_metrics.append(dict(model=label, fold=fold, roc_auc=roc_auc_score(obs, scores),
                                 brier=brier_score_loss(obs, scores), log_loss=log_loss(obs, scores),
                                 seconds=seconds))

    folds = StratifiedKFold(args.folds, shuffle=True, random_state=args.seed)
    with ProcessPoolExecutor(max_workers=args.jobs) as executor:
        for fold, (tr, te) in enumerate(folds.split(x, y), start=1):
            imp = SimpleImputer(strategy="median")
            a, b = imp.fit_transform(x[tr]), imp.transform(x[te])
            # Median for continuous variables; the mode preserves valid coded categories.
            cat = [i for i, name in enumerate(FEATURES) if name not in CONT]
            cat_imp = SimpleImputer(strategy="most_frequent")
            a[:, cat], b[:, cat] = cat_imp.fit_transform(x[tr][:, cat]), cat_imp.transform(x[te][:, cat])
            cont = [i for i, name in enumerate(FEATURES) if name in CONT]
            def encode(numerical):
                return ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), cat),
                                          ("num", numerical, cont)])
            models = {
                "Logistic regression": make_pipeline(encode(StandardScaler()), LogisticRegression(max_iter=2000)),
                "Random forest": make_pipeline(encode("passthrough"), RandomForestClassifier(n_estimators=300, min_samples_leaf=3,
                                                        random_state=args.seed)),
            }
            if args.tabpfn:
                models[TABPFN_LABEL] = make_tabpfn(args.seed)
            for label, model in models.items():
                start = perf_counter()
                prob = model.fit(a, y[tr]).predict_proba(b)[:, 1]
                record(label, te, prob, perf_counter() - start)
            a, b, sizes = digitize(a, b)
            a = np.column_stack([a, y[tr]])
            seeds = [None] + [args.seed + fold * (args.bootstrap + 1) + i for i in range(args.bootstrap)]
            for criterion in ("BIC", "BDeu"):
                jobs = [(a, b, sizes, criterion, s, 5.0) for s in seeds]
                single, *boot = list(executor.map(network_job, jobs))
                label = criterion + " single"
                record(label, te, single[0], single[2])
                if fold == 1:
                    single_rows += [dict(model=label, source=s, target=t) for s, t in single[1]]
                label = criterion + " bootstrap"
                probs = np.array([item[0] for item in boot])
                record(label, te, probs.mean(axis=0), sum(item[2] for item in boot))
                uncertainty.setdefault(label, np.empty(len(y)))[te] = probs.std(axis=0, ddof=1)
                entries = edge_counts.setdefault(label, dict.fromkeys(permutations(COLS, 2), 0))
                for _, links, _ in boot:
                    for link in links:
                        entries[link] += 1
            print(f"Finished fold {fold}/{args.folds}", flush=True)
    metrics, calibration, disagreement, stability = [], [], [], []
    for label, prob in preds.items():
        metrics.append(dict(model=label, roc_auc=roc_auc_score(y, prob),
                            brier=brier_score_loss(y, prob), log_loss=log_loss(y, prob),
                            seconds=times[label]))
        calibration += [dict(model=label, **row) for row in binned(prob, y, prob, 5, False)]
        if label in uncertainty:
            disagreement += [dict(model=label, **row) for row in binned(prob, y, uncertainty[label], 4, True)]
            stability += [dict(model=label, source=s, target=t, frequency=n / (args.folds * args.bootstrap))
                          for (s, t), n in edge_counts[label].items()]
    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("metrics", metrics), ("fold_metrics", fold_metrics), ("calibration", calibration),
                       ("disagreement", disagreement), ("edge_stability", stability),
                       ("single_networks", single_rows)):
        pd.DataFrame(rows).to_csv(args.out / f"{name}.csv", index=False)
    print(pd.DataFrame(metrics).to_string(index=False))


if __name__ == "__main__":
    main()
