import numpy as np
import pandas as pd

from freight import RESULTS
from freight.models.sample import EXTENDED, SENSITIVITY

from .bootstrap import blocks


def contrast(frame):
    costs = frame[["period"]].copy()
    base = np.where(frame.base > frame.forward, frame.forward, frame.target)
    full = np.where(frame.full > frame.forward, frame.forward, frame.target)
    costs["delta"] = full - base
    bounds = blocks(costs, ["delta"], 3)
    return len(costs), costs.delta.mean(), bounds["delta_3_lo"], bounds["delta_3_hi"]


def market_definition(pred):
    rows = []
    for mode in (*EXTENDED, "pooled"):
        data = pred[pred["mode"] == mode]
        for (h, family), g in data.groupby(["horizon", "family"]):
            common = g[g.location != "Lower Ohio"]
            local = g[g.location == "St. Louis"]
            for sample, x in (("common six", common), ("St. Louis", local), ("all fitted", g)):
                rows.append([mode, sample, h, family, *contrast(x)])
    pd.DataFrame(
        rows, columns=["training", "scoring", "h", "family", "n", "change", "lo", "hi"]
    ).to_csv(RESULTS / "market_definition.csv", index=False)


def sensitivity(pred):
    x = pred[pred.family == "hgb"]
    primary = x[x["mode"] == "pooled"]
    early = primary[primary.date.dt.day <= 15]
    latest = early.groupby(["horizon", "location", early.date.dt.to_period("M")]).date.transform(
        "max"
    )
    shock = primary.date.dt.year.eq(2022)
    samples = {key: x[x["mode"] == key] for key in ("pooled", *SENSITIVITY)}
    samples["midmonth"] = early[early.date == latest]
    samples["without_shock"] = primary[~shock]
    samples["shock"] = primary[shock]
    samples["seven_alternate"] = x[x["mode"] == "seven_alternate"]
    rows = []
    for name, frame in samples.items():
        for h, group in frame.groupby("horizon"):
            rows.append([name, h, *contrast(group)])
    assert len(rows) == 22
    pd.DataFrame(rows, columns=["sample", "h", "n", "change", "lo", "hi"]).to_csv(
        RESULTS / "sensitivity.csv", index=False
    )
