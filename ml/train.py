"""Publication-based train/validation/test split, RFE, model selection, final test, repeated-split check."""
import hashlib, json, warnings
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.feature_selection import RFECV
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from clean import OUT, ROOT
from features import featurize, parse_composition

warnings.filterwarnings("ignore")
SEED = 42
# name: (reaction, column, log-transform)
TARGETS = {
    "HER_eta10": ("HER", "eta@10 (mV)", True), "OER_eta10": ("OER", "eta@10 (mV)", True),
    "HER_eta100": ("HER", "eta@100 (mV)", True), "OER_eta100": ("OER", "eta@100 (mV)", True),
    "HER_tafel": ("HER", "Tafel slope (mV dec-1)", True), "OER_tafel": ("OER", "Tafel slope (mV dec-1)", True),
    "HER_Rct": ("HER", "Rct (ohm)", True), "OER_Rct": ("OER", "Rct (ohm)", True),
    "HER_Cdl": ("HER", "Cdl (mF cm-2)", True), "OER_Cdl": ("OER", "Cdl (mF cm-2)", True),
    "Overall_cell_voltage": ("Overall", "Cell voltage @10 (V, overall)", False),
}
MIN_ROWS, MIN_PAPERS = 50, 15


def load():
    d = pd.read_csv(OUT / "data_clean.csv")
    over = pd.read_csv(ROOT / "ml" / "composition_overrides.csv")
    over = dict(zip(over["Serial No."], over["Composition (fill in)"]))
    rows = []
    for _, r in d.iterrows():
        manual = over.get(r["Serial No."])
        name = manual if isinstance(manual, str) and manual.strip() else r["Catalyst / Material"]
        rows.append(featurize(name, r["Material class"], r["medium"], r["conc_M"], r["seawater"], r["temperature_C"],
                              r["substrate_group"], r["Synthesis method"], r["Mass loading (mg cm-2)"]))
    X = pd.get_dummies(pd.DataFrame(rows, index=d.index), columns=["class", "medium", "substrate"], dtype=float)
    return d, X


def publication_split(d):
    """Assign whole papers to train/val/test (~70/15/15). Picks the draw whose row counts are best balanced
    for every target; only counts are looked at, never the measured values."""
    have = pd.DataFrame({k: (d.Reaction == r) & d[c].notna() for k, (r, c, _) in TARGETS.items()})
    per_paper = have.groupby(d.DOI).sum()
    want = np.array([0.70, 0.15, 0.15])
    rng, best = np.random.default_rng(SEED), None
    for _ in range(4000):
        lab = rng.choice(3, size=len(per_paper), p=want)
        share = np.array([per_paper[lab == i].sum() for i in range(3)]) / per_paper.sum().values
        score = np.abs(share - want[:, None]).mean()
        if best is None or score < best[0]:
            best = (score, lab)
    names = dict(zip(per_paper.index, np.array(["train", "validation", "test"])[best[1]]))
    return d.DOI.map(names)


def candidates():
    linear = lambda m: make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(), m)
    tree = lambda m: make_pipeline(SimpleImputer(strategy="constant", fill_value=-1), m)
    for leaf in (1, 2, 5):
        for mf in (0.4, 1.0):
            yield f"ExtraTrees leaf={leaf} mf={mf}", tree(ExtraTreesRegressor(300, min_samples_leaf=leaf, max_features=mf, random_state=SEED, n_jobs=-1))
            yield f"RandomForest leaf={leaf} mf={mf}", tree(RandomForestRegressor(300, min_samples_leaf=leaf, max_features=mf, random_state=SEED, n_jobs=-1))
    for lr in (0.03, 0.1):
        for depth in (3, 6):
            yield f"HistGB lr={lr} depth={depth}", HistGradientBoostingRegressor(learning_rate=lr, max_depth=depth, max_iter=200, loss="absolute_error", random_state=SEED)
    for a in (1, 10, 50):
        yield f"Ridge a={a}", linear(Ridge(alpha=a))
    for k in (5, 10, 20):
        yield f"kNN k={k}", linear(KNeighborsRegressor(k, weights="distance"))
    for c in (1, 10):
        yield f"SVR C={c}", linear(SVR(C=c))


def rfe(X, y, groups):
    sel = RFECV(ExtraTreesRegressor(100, min_samples_leaf=2, max_features=0.5, random_state=SEED, n_jobs=-1),
                step=4, min_features_to_select=6, cv=GroupKFold(5), scoring="neg_mean_absolute_error")
    sel.fit(X.fillna(-1), y, groups=groups)
    return list(X.columns[sel.support_]), sel.cv_results_


def metrics(y, p):
    return dict(MAE=float(np.abs(p - y).mean()), RMSE=float(np.sqrt(((p - y) ** 2).mean())),
                R2=float(1 - ((p - y) ** 2).sum() / ((y - y.mean()) ** 2).sum()))


def main():
    d, X = load()
    d["split"] = publication_split(d)
    d[["Serial No.", "Paper No.", "DOI", "split"]].to_csv(OUT / "split.csv", index=False)
    (OUT / "models").mkdir(exist_ok=True)
    results, feats, curves, repeats = [], {}, [], []
    # results saved by an earlier run are reused only if the data and code have not changed
    inputs = [OUT / "data_clean.csv", ROOT / "ml" / "composition_overrides.csv", ROOT / "ml" / "features.py", ROOT / "ml" / "train.py"]
    stamp = hashlib.sha256(b"".join(p.read_bytes() for p in inputs)).hexdigest()[:12]
    for key, (reaction, col, log) in TARGETS.items():
        done = OUT / "checkpoints" / stamp / f"{key}.json"
        if done.exists():                                         # finished in an earlier run
            c = json.loads(done.read_text())
            results.append(c["result"]); feats[key] = c["features"]; curves += c["curves"]; repeats += c["repeats"]
            print(key, "already done, loaded from checkpoint", flush=True)
            continue
        m = (d.Reaction == reaction) & d[col].notna()
        Xt, y, g, part = X[m], d.loc[m, col].to_numpy(float), d.loc[m, "DOI"].to_numpy(), d.loc[m, "split"].to_numpy()
        if m.sum() < MIN_ROWS or len(set(g)) < MIN_PAPERS:
            print(key, "skipped: too few data", int(m.sum()), len(set(g)))
            continue
        f = (np.log1p if log else (lambda v: v))
        inv = (np.expm1 if log else (lambda v: v))
        tr, va, te = part == "train", part == "validation", part == "test"
        Xt = Xt.loc[:, Xt[tr].nunique() > 1]                      # constant columns, judged on train only

        chosen, cv = rfe(Xt[tr], f(y[tr]), g[tr])
        curves += [dict(target=key, n_features=int(n), cv_MAE=-s) for n, s in zip(cv["n_features"], cv["mean_test_score"])]
        best = None
        for setname, cols in (("RFE", chosen), ("all", list(Xt.columns))):
            for name, model in candidates():
                model.fit(Xt[tr][cols], f(y[tr]))
                err = np.abs(inv(model.predict(Xt[va][cols])) - y[va]).mean()
                if best is None or err < best[0]:
                    best = (err, name, setname, cols, model)
        err, name, setname, cols, model = best
        val = metrics(y[va], inv(model.predict(Xt[va][cols])))

        final = clone(model).fit(Xt[~te][cols], f(y[~te]))
        pred = inv(final.predict(Xt[te][cols]))
        test = metrics(y[te], pred)
        base = np.abs(np.median(y[~te]) - y[te]).mean()

        skill = []                                                # repeat with other paper splits
        for i, (a, b) in enumerate(GroupShuffleSplit(10, test_size=0.2, random_state=SEED).split(Xt, y, g)):
            c, _ = rfe(Xt.iloc[a], f(y[a]), g[a])
            mod = make_pipeline(SimpleImputer(strategy="constant", fill_value=-1),
                                ExtraTreesRegressor(300, min_samples_leaf=2, max_features=0.5, random_state=SEED, n_jobs=-1))
            p = inv(mod.fit(Xt.iloc[a][c], f(y[a])).predict(Xt.iloc[b][c]))
            mb = np.abs(np.median(y[a]) - y[b]).mean()
            mm = metrics(y[b], p)
            skill.append(1 - mm["MAE"] / mb)
            repeats.append(dict(target=key, repeat=i, baseline_MAE=mb, **mm))
        skill = np.array(skill)
        test_skill = 1 - test["MAE"] / base
        status = ("usable" if test_skill >= 0.1 and skill.mean() >= 0.1 else
                  "weak" if skill.mean() >= 0.05 else "no better than guessing")

        results.append(dict(target=key, rows=int(m.sum()), papers=len(set(g)), n_train=int(tr.sum()), n_val=int(va.sum()),
                            n_test=int(te.sum()), model=name, features=setname, n_features=len(cols),
                            val_MAE=val["MAE"], val_R2=val["R2"], test_MAE=test["MAE"], test_RMSE=test["RMSE"], test_R2=test["R2"],
                            baseline_test_MAE=base, repeat_skill_mean=skill.mean(), repeat_skill_std=skill.std(), status=status))
        feats[key] = dict(rfe_selected=chosen, used=cols)
        pd.DataFrame(dict(actual=y[te], predicted=pred, DOI=g[te])).to_csv(OUT / f"test_predictions_{key}.csv", index=False)
        errors = np.abs(np.r_[pred - y[te], inv(model.predict(Xt[va][cols])) - y[va]])
        deploy = clone(model).fit(Xt[cols], f(y))                 # refit on everything for new materials
        joblib.dump(dict(model=deploy, cols=cols, log=log, err80=float(np.quantile(errors, 0.8)), status=status,
                         seen={c[5:] for c in Xt.columns if c.startswith("frac_") and (Xt[c] > 0).sum() >= 10}),
                    OUT / "models" / f"{key}.joblib")
        print(f"{key}: {name} [{setname} {len(cols)}] val {val['MAE']:.3g} test {test['MAE']:.3g} vs {base:.3g}; "
              f"repeat skill {skill.mean():+.2f}±{skill.std():.2f} -> {status}", flush=True)
        pd.DataFrame(results).round(3).to_csv(OUT / "results.csv", index=False)
        done.parent.mkdir(parents=True, exist_ok=True)
        done.write_text(json.dumps(dict(result=results[-1], features=feats[key],
                                        curves=[c for c in curves if c["target"] == key],
                                        repeats=[r for r in repeats if r["target"] == key])))
    pd.DataFrame(results).round(3).to_csv(OUT / "results.csv", index=False)
    json.dump(feats, open(OUT / "selected_features.json", "w"), indent=1)
    pd.DataFrame(curves).to_csv(OUT / "rfe_curves.csv", index=False)
    pd.DataFrame(repeats).round(3).to_csv(OUT / "repeated_splits.csv", index=False)


if __name__ == "__main__":
    main()
