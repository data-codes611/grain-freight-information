import numpy as np
import pandas as pd

from freight import RESULTS

from . import read
from .panel import panel
from .quotes import TARIFF


def observed_rates():
    rates = {}
    for h, series in [(0, "spot"), (1, "near"), (3, "deferred")]:
        r = read("freight/" + series)
        r = r[r.location != "Lower Ohio"].copy()
        r["period"] = (r.date.dt.to_period("M") + h).astype(str)
        if h:
            assert (r.period.str[-2:].astype(int) == r.rate_month).all()
        r["usd"] = r.rate * r.location.map(TARIFF) / 100
        assert not r.duplicated(["date", "location"]).any()
        rates[h] = r.sort_values("date")
    return rates


def weekly_check(rates):
    printed = read("freight/weekly")
    raw = pd.concat([d.assign(horizon=h) for h, d in rates.items()])
    keys = ["date", "location", "horizon"]
    check = printed.merge(raw[keys + ["rate"]], on=keys, how="left", validate="1:1", indicator=True)
    assert check["_merge"].eq("both").all()
    check = check.drop(columns="_merge").rename(columns={"rate": "raw"})
    check["difference"] = check.raw - check.printed
    assert check.issue.nunique() == 8 and len(check) == 144 and check.raw.count() == 131
    assert check.printed.isna().equals(check.raw.isna())
    assert check.difference.abs().max() <= 0.5
    check.to_csv(RESULTS / "weekly.csv", index=False)


def evaluate_quotes():
    rates = observed_rates()
    weekly_check(rates)
    s = (
        rates[0]
        .groupby(["location", "period"])
        .usd.agg(["mean", "count", "first", "last"])
        .reset_index()
    )
    d = panel()[0]
    d = d[d.location != "Lower Ohio"].copy()
    f = pd.concat([rates[h].assign(horizon=h) for h in (1, 3)])
    a = d.merge(
        f[["date", "location", "horizon", "period", "usd"]],
        on=["date", "location", "horizon", "period"],
        validate="1:1",
    )
    a = a.merge(s, on=["location", "period"], validate="m:1")
    assert len(a) == len(d) and a["count"].min() >= 2 and (a["count"] == a.n_spot).all()
    np.testing.assert_allclose(a["mean"], a.target, rtol=0, atol=1e-10)
    np.testing.assert_allclose(a.usd, a.forward, rtol=0, atol=1e-10)
    assert (a.decision_at == a.date + pd.Timedelta(days=3)).all()
    assert (a.mature_at == a.delivery_end + pd.Timedelta(days=7)).all()
    assert (a.decision_at < a.delivery_start).all()
    assert (a.mature_at <= "2026-12-12").all()
    bars = read("river/traffic")
    bars = (
        bars[(bars.direction == "Up") & (bars.type == "Empty")]
        .pivot(index="date", columns="lock", values="barge_count")
        .sort_index()
    )
    for lag in (5, 12, 19):
        q = panel(lag)[0]
        q = q[q.location != "Lower Ohio"]
        assert set(q.row_id) == set(a.row_id)
        for src, delay in [("empty", lag), ("flow", lag), ("fuel", 3), ("hydro", 3)]:
            stamp = q[src + "_source_date"] + pd.Timedelta(days=delay)
            assert (stamp == q[src + "_available_at"]).all() and (stamp <= q.decision_at).all()
        idx = bars.index.searchsorted(q.decision_at - pd.Timedelta(days=lag), side="right") - 1
        assert (idx >= 0).all() and (q.empty_source_date == bars.index[idx]).all()
        for lock, key in [
            ("Miss Locks 27", "miss"),
            ("Ohio Olmsted", "ohio"),
            ("Ark Lock 1", "ark"),
        ]:
            level = np.log1p(bars[lock])
            for name, values in dict(
                log=level,
                change4=level.diff(4),
                anomaly13=level - level.shift(1).rolling(13, min_periods=8).mean(),
                lag2=level.shift(2),
                lag8=level.shift(8),
            ).items():
                np.testing.assert_allclose(
                    q[f"empty_{key}_up_empty_{name}"],
                    values.iloc[idx],
                    rtol=0,
                    atol=1e-10,
                    equal_nan=True,
                )
    test = a[a.split == "test"]
    assert test.row_id.nunique() == len(test) == 3408

    cols = [
        "row_id",
        "date",
        "location",
        "horizon",
        "period",
        "forward",
        "target",
        "count",
        "first",
        "last",
        "empty_source_date",
        "decision_at",
    ]
    q = test[cols].sort_values("row_id").copy()
    q.to_csv(RESULTS / "quotes.csv", index=False)
    stats = []
    for market, tariff in TARIFF.items():
        if market == "Lower Ohio":
            continue
        sub = q[q.location == market]
        one, three = (sub[sub.horizon == h] for h in (1, 3))
        stats.append(
            [
                market,
                tariff,
                len(one),
                len(three),
                one.period.nunique(),
                three.period.nunique(),
                len(set(one.period) & set(three.period)),
                one.forward.median(),
                three.forward.median(),
            ]
        )
    pd.DataFrame(
        stats,
        columns=[
            "market",
            "tariff",
            "near_quotes",
            "deferred_quotes",
            "near_months",
            "deferred_months",
            "paired",
            "near_median",
            "deferred_median",
        ],
    ).to_csv(RESULTS / "coverage.csv", index=False)
    return q
