import numpy as np

from freight import RESULTS
from freight.inputs.panel import panel


def decisions(predictions, q):
    d = panel()[0]
    d = d[d.location != "Lower Ohio"].copy()
    d["diff"] = d.target - d.forward
    d["month"] = d.delivery_start.dt.month
    q["year"] = q.date.dt.year
    q["month"] = q.period.str[-2:].astype(int)
    q["season"] = np.nan
    keys = ["location", "horizon"]
    for cut, x in q.groupby(q.decision_at.dt.to_period("Q").dt.start_time):
        tr = d[d.mature_at < cut]
        assert tr.mature_at.max() < x.decision_at.min()
        g = tr.groupby(keys + ["month"])["diff"].mean()
        s = x.join(g, on=keys + ["month"]).join(
            tr.groupby(keys)["diff"].mean().rename("fallback"), on=keys
        )
        q.loc[x.index, "season"] = s["diff"].fillna(s.fallback)
    assert q.season.notna().all()
    q["seasonal"] = np.where(q.season > 0, q.forward, q.target)
    p = predictions.drop(columns="date").copy()
    p["mode"] = p["mode"].mask(p["mode"] == p.location, "transfer")
    p = p.merge(
        q, on=["row_id", "location", "horizon", "period"], validate="m:1", suffixes=("", "_raw")
    )
    for col in ["target", "forward"]:
        np.testing.assert_allclose(p[col], p[col + "_raw"], rtol=0, atol=1e-10)
    for v in ["base", "full"]:
        p["q" + v] = (p[v] > p.forward).astype(int)
        p["c" + v] = np.where(p["q" + v], p.forward, p.target)
        p["mae" + v] = (p[v] - p.target).abs()
    p["change"] = p.qfull - p.qbase
    p["delta"] = p.cfull - p.cbase
    p["vs_forward"] = p.cfull - p.forward
    p["vs_season"] = p.cfull - p.seasonal
    p["first_delta"] = p.change * (p.forward - p["first"])
    p["last_delta"] = p.change * (p.forward - p["last"])
    np.testing.assert_allclose(p.delta, p.change * (p.forward - p.target), atol=1e-10)
    assert p.groupby(["mode", "family"]).size().eq(len(q)).all() and len(p) == len(q) * 12
    assert not p.duplicated(["row_id", "mode", "family"]).any()
    p.to_parquet(RESULTS / "decisions.parquet", index=False)

    return p
