from itertools import product

import numpy as np
import pandas as pd

from freight import RESULTS
from freight.inference.bootstrap import blocks
from freight.inputs.panel import build_template


def settlement(d):
    spot = build_template()[2].copy()
    spot["period"] = spot.period.astype(str)
    cell = ["location", "period"]
    quotes = spot.groupby(cell).s.agg(["min", "max", "mean"]).dropna()
    rows = []
    details = []
    for (mode, family), x in d.groupby(["mode", "family"]):
        w = (
            x.assign(intercept=x.change * x.forward)
            .groupby(cell + ["horizon"])[
                ["intercept", "change", "delta", "first_delta", "last_delta"]
            ]
            .mean()
        )
        z = (
            w.xs(1, level="horizon")
            .join(w.xs(3, level="horizon"), how="inner", lsuffix="1", rsuffix="3")
            .join(quotes)
        )
        assert len(z) == 404 and z["mean"].notna().all()
        z["mode"] = mode
        z["family"] = family
        for suffix, a, b in [("one", 1, 0), ("three", 0, 1), ("gap", -1, 1)]:
            intercept = a * z.intercept1 + b * z.intercept3
            slope = -a * z.change1 - b * z.change3
            center = intercept + slope * z["mean"]
            np.testing.assert_allclose(center, a * z.delta1 + b * z.delta3, atol=1e-10)
            left = intercept + slope * z["min"]
            right = intercept + slope * z["max"]
            z[suffix + "_lo"] = np.minimum(left, right)
            z[suffix + "_hi"] = np.maximum(left, right)
            z[suffix] = center
            z[suffix + "_first"] = a * z.first_delta1 + b * z.first_delta3
            z[suffix + "_last"] = a * z.last_delta1 + b * z.last_delta3
            assert (z[suffix + "_lo"] <= center + 1e-9).all() and (
                center <= z[suffix + "_hi"] + 1e-9
            ).all()
            # Exhaust all endpoints for the five cells with the largest ranges.
            i = (left - right).abs().nlargest(5).index
            sums = [sum(t) for t in product(*zip(left.loc[i], right.loc[i]))]
            np.testing.assert_allclose(
                [min(sums), max(sums)],
                [z.loc[i, suffix + "_lo"].sum(), z.loc[i, suffix + "_hi"].sum()],
            )
        for region, v in [("ALL", z), *z.groupby(level="location")]:
            ids = dict(mode=mode, model=family, region=region, n=len(v))
            months = v.groupby(level="period").gap.agg(["sum", "count"])
            omit = (v.gap.sum() - months["sum"]) / (len(v) - months["count"])
            ids.update(omit_min=omit.min(), omit_max=omit.max(), ex_oct22=omit.loc["2022-10"])
            for k in ["one", "three", "gap"]:
                for suffix in ["", "_lo", "_hi", "_first", "_last"]:
                    ids[k + suffix] = v[k + suffix].mean()
            assert ids["gap_lo"] >= ids["three_lo"] - ids["one_hi"] - 1e-10
            assert ids["gap_hi"] <= ids["three_hi"] - ids["one_lo"] + 1e-10
            ids.update(blocks(v.reset_index(), ["gap", "gap_lo", "gap_hi"], 3))
            ids.update(blocks(v.reset_index(), ["gap", "gap_lo", "gap_hi"], 6))
            rows.append(ids)
        details.append(z.reset_index())
    pd.concat(details).to_csv(RESULTS / "settlement_cells.csv", index=False)
    r = pd.DataFrame(rows)
    r.to_csv(RESULTS / "settlement.csv", index=False)
