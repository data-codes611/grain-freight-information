import numpy as np
import pandas as pd

from freight import RESULTS
from freight.inference.bootstrap import blocks


def cvar(values, alpha=0.9):
    """Exact empirical upper-tail mean, including fractional boundary mass."""
    a = np.sort(np.asarray(values, dtype=float))[::-1]
    assert len(a) and np.isfinite(a).all() and 0 <= alpha < 1
    mass = (1 - alpha) * len(a)
    k = int(np.floor(mass + 1e-12))
    total = a[:k].sum()
    if k < len(a):
        total += max(0, mass - k) * a[k]
    return float(total / mass)


def costs(p):
    summary = []
    drops = []
    contrasts = []
    cells = []
    for (mode, h, fam), z in p.groupby(["mode", "horizon", "family"]):
        for region, x in [("ALL", z), *z.groupby("location")]:
            ids = dict(mode=mode, h=h, model=fam, region=region)
            gain = (-x.delta.clip(upper=0)).mean()
            loss = x.delta.clip(lower=0).mean()
            ch = x.change.ne(0)
            assert abs(loss - gain - x.delta.mean()) < 1e-10
            r = dict(
                **ids,
                n=len(x),
                months=x.period.nunique(),
                switches=ch.sum(),
                to_forward=x.change.gt(0).sum(),
                to_spot=x.change.lt(0).sum(),
                wins=(x.delta < 0).sum(),
                saved=gain,
                added=loss,
                qbase=x.qbase.mean(),
                qfull=x.qfull.mean(),
                per_switch=x.delta[ch].mean(),
                to_forward_cost=x.delta.where(x.change == 1, 0).mean(),
                to_spot_cost=x.delta.where(x.change == -1, 0).mean()
            )
            for c in [
                "cbase",
                "cfull",
                "maebase",
                "maefull",
                "delta",
                "target",
                "forward",
                "seasonal",
                "first_delta",
                "last_delta",
                "vs_forward",
                "vs_season",
            ]:
                r[c] = x[c].mean()
            for c in ["target", "forward", "seasonal", "cbase", "cfull"]:
                r["tail_" + c] = cvar(x[c])
            for b in (3, 6):
                r.update(blocks(x, ["delta", "vs_forward", "vs_season"], b))
            for unit in ["period", "year", "location"]:
                if x[unit].nunique() < 2:
                    continue
                v = x.groupby(unit).delta.agg(["sum", "count"])
                v["omit"] = (x.delta.sum() - v["sum"]) / (len(x) - v["count"])
                r[unit + "_min"] = v.omit.min()
                r[unit + "_max"] = v.omit.max()
                for key, t in v.iterrows():
                    drops.append(
                        dict(
                            **ids,
                            unit=unit,
                            excluded=key,
                            n=t["count"],
                            contribution=t["sum"] / len(x),
                            remaining=t.omit
                        )
                    )
            summary.append(r)
        if mode == "pooled":
            m = (
                z.groupby(["period", "location"])[["delta", "vs_forward", "vs_season"]]
                .mean()
                .reset_index()
            )
            m["h"] = h
            m["model"] = fam
            cells.append(m)
    s = pd.DataFrame(summary)
    s.to_csv(RESULTS / "comparison.csv", index=False)
    pd.DataFrame(drops).to_csv(RESULTS / "influence.csv", index=False)
    c = pd.concat(cells)
    c = c[c.groupby(["model", "period", "location"]).h.transform("nunique") == 2]
    c = c.pivot(index=["model", "period", "location"], columns="h", values="delta").reset_index()
    c.columns = ["model", "period", "location", "one", "three"]
    c["gap"] = c.three - c.one
    c.to_csv(RESULTS / "matched_cells.csv", index=False)
    for fam, x in c.groupby("model"):
        for market, z in [("ALL", x), *x.groupby("location")]:
            cols = ["one", "three", "gap"]
            contrasts.append(
                dict(
                    model=fam,
                    region=market,
                    n=len(z),
                    months=z.period.nunique(),
                    **z[cols].mean().to_dict(),
                    **blocks(z, cols, 3),
                    **blocks(z, cols, 6)
                )
            )
    pd.DataFrame(contrasts).to_csv(RESULTS / "matched.csv", index=False)
    return s
