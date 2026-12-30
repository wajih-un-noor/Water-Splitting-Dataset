"""Final HER overpotential model: repeated publication-split test, calibrated range, warnings, saved bundle.

Run clean.py first. Writes outputs_final/model.joblib and outputs_final/report.json.
"""
import json, warnings
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
import train
from features import parse_composition, METALS

warnings.filterwarnings("ignore")
ML = train.ROOT / "ml"
OUT = ML / "outputs_final"
ETA = "eta@10 (mV)"
MIN_PAPERS = 3      # an element seen in fewer training publications is "rare"
FAR = 0.5           # composition distance above which there is no similar training material
SPLITS = 40


def model():
    return HistGradientBoostingRegressor(learning_rate=0.03, max_depth=4, max_iter=200, loss="absolute_error",
                                         min_samples_leaf=5, random_state=42)


def load(folder):
    train.OUT = folder
    d, X = train.load()
    m = d.Reaction.eq("HER") & d[ETA].notna()
    return d[m], X[m]


def fractions(X):
    return X[[f"frac_{m}" for m in METALS]].to_numpy()


def distance(a, b):
    """Share of metal atoms that differ between compositions: 0 = same metals and amounts, 1 = nothing shared."""
    return 0.5 * np.abs(a[:, None, :] - b[None, :, :]).sum(axis=2)


def range_width(X, y, groups):
    """80% half-width on the log scale, from errors on publications held out inside the training data."""
    err = np.zeros(len(y))
    for a, b in GroupKFold(5).split(X, y, groups):
        err[b] = np.abs(model().fit(X.iloc[a], np.log1p(y[a])).predict(X.iloc[b]) - np.log1p(y[b]))
    return float(np.quantile(err, 0.8))


def flags(Xtr, gtr, Xte):
    A, B = fractions(Xtr), fractions(Xte)
    papers = np.array([len(set(gtr[A[:, j] > 0])) for j in range(A.shape[1])])
    rare = ((B > 0) & (papers < MIN_PAPERS)).any(axis=1)
    far = distance(B, A).min(axis=1) > FAR
    nometal = B.sum(axis=1) == 0
    return {"rare_element": rare, "no_similar_material": far, "no_metal": nometal}


def evaluate(d, X, full=True):
    y, g = d[ETA].to_numpy(float), d.DOI.to_numpy()
    rows, per_row = [], []
    for tr, te in GroupShuffleSplit(SPLITS, test_size=0.2, random_state=0).split(X, y, g):
        pred = model().fit(X.iloc[tr], np.log1p(y[tr])).predict(X.iloc[te])
        p = np.expm1(pred)
        r = dict(mae=np.abs(p - y[te]).mean(), median_error=np.median(np.abs(p - y[te])),
                 guess=np.abs(np.median(y[tr]) - y[te]).mean())
        # simple baseline: median of training rows with the same noble/non-noble status and electrolyte
        k = pd.DataFrame(dict(noble=X.noble_fraction.gt(0).to_numpy(), medium=d.medium.to_numpy(), y=y))
        med = k.iloc[tr].groupby(["noble", "medium"]).y.median().to_dict()
        base = [med.get((a, b), np.median(y[tr])) for a, b in zip(k.noble.iloc[te], k.medium.iloc[te])]
        r["simple"] = np.abs(base - y[te]).mean()
        if full:
            q = range_width(X.iloc[tr], y[tr], g[tr])
            inside = np.abs(pred - np.log1p(y[te])) <= q
            r["coverage"] = inside.mean()
            f = flags(X.iloc[tr], g[tr], X.iloc[te])
            f["predicted_above_150"] = p > 150
            per_row.append(pd.DataFrame(dict(err=np.abs(p - y[te]), inside=inside, **f)))
        rows.append(r)
    r = pd.DataFrame(rows)
    return r, pd.concat(per_row) if full else None


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if not (ML / "outputs" / "data_clean.csv").exists():
        raise SystemExit("Cleaned data not found. Run: python3 ml/clean.py first.")
    d, X = load(ML / "outputs")
    after, per_row = evaluate(d, X)
    y, g = d[ETA].to_numpy(float), d.DOI.to_numpy()

    report = dict(rows=len(d), publications=int(d.DOI.nunique()), splits=SPLITS,
                  MAE=after.mae.mean(), MAE_low=after.mae.quantile(0.1),
                  MAE_high=after.mae.quantile(0.9), median_error=after.median_error.mean(), guess_MAE=after.guess.mean(), simple_baseline_MAE=after.simple.mean(),
                  range_target=0.8, range_actual=after.coverage.mean(), warnings={})
    for name in [c for c in per_row.columns if c not in ("err", "inside")]:
        on, off = per_row[per_row[name]], per_row[~per_row[name]]
        report["warnings"][name] = dict(share=len(on) / len(per_row), error_flagged=on.err.mean(),
                                        error_not_flagged=off.err.mean(), inside_flagged=on.inside.mean())
    print(json.dumps(report, indent=2, default=float))
    (OUT / "report.json").write_text(json.dumps(report, indent=2, default=float))

    A = fractions(X)
    table = d[["Catalyst / Material", ETA, "medium", "substrate_group", "DOI"]].reset_index(drop=True)
    joblib.dump(dict(model=model().fit(X, np.log1p(y)), cols=list(X.columns), q=range_width(X, y, g), fractions=A,
                     papers={m: len(set(g[A[:, j] > 0])) for j, m in enumerate(METALS)}, table=table,
                     substrates=sorted(d.substrate_group.dropna().unique()), classes=sorted(d["Material class"].dropna().unique()),
                     report=report), OUT / "model.joblib", compress=3)
    print("saved", OUT / "model.joblib")


if __name__ == "__main__":
    main()
