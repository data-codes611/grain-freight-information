"""Replay six-market fits, then test transfer and the two specification checks."""
from common import ROOT, np, json
from concurrent.futures import ProcessPoolExecutor
import importlib
import pandas as pd

ex = importlib.import_module("04_experiments")
out = ROOT / "revision"
raw = ROOT / "outputs/tables"
cfg = json.loads((ROOT / "data/processed/features.json").read_text())["5"]
panel = pd.read_parquet(ROOT / "data/processed/panel_lag5.parquet")
panel = panel[panel.location != "Lower Ohio"].sort_values(["decision_at", "location"])
markets = sorted(panel.location.unique())
assert len(markets) == 6

def run(job):
    mode, h, family = job
    d = panel[panel.horizon == h].copy()
    dollars = mode in ("spread","fixed_spread")
    if dollars:
        d["basis"] = d.target - d.forward
    trainable = d[d.location != mode]
    held = mode in markets
    test = d[(d.split == "test") & ((d.location == mode) if held else True)]
    features = {v: [c for c in cfg[v] if c != "market_Lower Ohio" and
                    (mode != "curve" or not c.startswith(("flow_", "fuel_", "hydro_")))]
                for v in ("base", "full")}
    assert set(features["full"]) - set(features["base"]) == set(cfg["return_features"])
    grid = [0.1, 10, 1000] if family == "ridge" else [7, 15]
    scores = []
    # Validation uses the original estimator and yearly cuts. On the dollar target,
    # use the raw prediction before the original basis-specific price transformation.
    for par in grid:
        losses = []
        for cols in features.values():
            if not dollars:
                z = ex.predict_schedule(trainable, cols, family, par, "2016-01-01", "2019-01-01", quarterly=False)
                z = z[z.mature_at < "2020-01-01"]
                loss = (np.where(z.pred_basis>0,z.forward,z.target).mean() if mode=="cost_basis"
                        else (z.pred_basis - z.basis).abs().mean())
            else:
                costs = []
                for cut in pd.date_range("2016-01-01","2019-01-01",freq="YS"):
                    tr = trainable[trainable.mature_at < cut]
                    va = trainable[(trainable.decision_at.dt.year == cut.year) & (trainable.mature_at < "2020-01-01")]
                    model = ex.estimator(family, par).fit(tr[cols], tr.basis)
                    costs.extend(np.where(model.predict(va[cols]) > 0, va.forward, va.target))
                loss = np.mean(costs)
            losses.append(loss)
        scores.append((np.mean(losses), par))
    param = min(scores)[1]
    if mode == "fixed_spread":
        param = json.loads((raw/"chosen_v2.json").read_text())[f"{h}_{family}"]
    parts = []
    for cut, te in test.groupby(test.decision_at.dt.to_period("Q").dt.start_time):
        tr = trainable[trainable.mature_at < cut]
        assert tr.mature_at.max() < cut <= te.decision_at.min()
        if held:
            assert set(tr.location).isdisjoint(te.location) and tr.location.nunique() == 5
        sub = te[["row_id","horizon","location","period","forward","target"]].copy()
        sub["family"], sub["mode"], sub["param"] = family, mode, param
        sub["fit_cut"], sub["last_label"], sub["n_train"] = cut, tr.mature_at.max(), len(tr)
        for v, cols in features.items():
            model = ex.estimator(family, param).fit(tr[cols], tr.basis)
            pred = model.predict(te[cols])
            sub[v] = te.forward + pred if dollars else te.forward * (1 + np.maximum(pred, -.99))
        parts.append(sub)
    result = pd.concat(parts, ignore_index=True)
    assert len(result) == len(test) and result.row_id.is_unique
    print(mode, h, family, param, len(result), flush=True)
    return result, [(mode,h,family,par,score,par==param) for score,par in scores]

if __name__ == "__main__":
    jobs = [(m,h,f) for m in ["pooled",*markets,"curve","spread","fixed_spread","cost_basis"] for h in (1,3) for f in ("hgb","ridge")]
    with ProcessPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(run, jobs))
    pred = pd.concat([r[0] for r in results], ignore_index=True)
    old = pd.read_parquet(raw/"predictions_v2.parquet").query("split=='test'")
    replay = pred[pred["mode"]=="pooled"].set_index(["row_id","family"]).sort_index()
    expected = old.pivot(index=["row_id","family"],columns="variant",values="pred_spot").sort_index()
    assert replay.index.equals(expected.index) and len(replay)==6816
    error = (replay[["base","full"]] - expected).abs().to_numpy().max()
    check = {"test_forecasts":int(expected.size), "maximum_abs_usd_difference":float(error),
             "changed_actions":int(((replay[["base","full"]].gt(replay.forward,axis=0)) != expected.gt(replay.forward,axis=0)).sum().sum())}
    print(check,flush=True)
    (out/"replay.json").write_text(json.dumps(check,indent=2))
    pred.to_parquet(out/"new_predictions.parquet",index=False)
    pd.DataFrame([s for r in results for s in r[1]],columns=["mode","horizon","family","parameter","validation_loss","selected"]).to_csv(out/"tuning.csv",index=False)
    assert error < 1e-7 and check["changed_actions"]==0
