import numpy as np
import pandas as pd

from freight import RESULTS
from freight.inference.bootstrap import blocks

from .risk import ce_intervals, cutoff, risk


def shifts(g, strata):
    # Uniform random subset within each eligibility cell, conditional on its size.
    freq = g.groupby(["location", "qbase"] + strata).change.transform("mean")
    return -freq * g.spread


def information(d, f, comparison):
    ref = comparison.query("region=='ALL'").set_index(["mode", "model", "h"])
    assert len(d) == 3408 * 12 and not d.duplicated(["row_id", "mode", "family"]).any()
    check = d.query("mode=='pooled' and family=='ridge'")
    for col in ("forward", "target"):
        pd.testing.assert_series_equal(
            check.set_index("row_id")[col].sort_index(), f.set_index("row_id")[col].sort_index()
        )
    d = pd.concat([d, f], ignore_index=True)
    d["cal"] = d.period.astype(str).str[-2:].astype(int)
    d["yr"] = d.period.astype(str).str[:4].astype(int)
    d["xbase"] = d.cbase - d.forward
    d["xfull"] = d.cfull - d.forward
    d["spread"] = d.target - d.forward
    d["mae"] = d.maefull - d.maebase
    d["mse"] = (d.full - d.target) ** 2 - (d.base - d.target) ** 2
    np.testing.assert_allclose(d.xfull, d.xbase + d.delta, atol=1e-12)
    np.testing.assert_allclose(d.delta, -d.change * d.spread, atol=1e-12)

    summary = []
    risks = []
    curves = []
    flows = []
    for (mode, fam, h), g in d.groupby(["mode", "family", "horizon"]):
        ids = dict(mode=mode, family=fam, h=h)
        g = g.copy()
        g["mix"] = shifts(g, ["cal"])
        g["placement"] = g.delta - g.mix
        g["mix_year"] = shifts(g, ["yr"])
        g["mix_origin"] = shifts(g, [])
        cols = ["mae", "mse", "xbase", "xfull", "delta"]
        res = dict(
            **ids,
            n=len(g),
            **g[cols + ["maebase", "maefull", "mix", "placement", "mix_year", "mix_origin"]]
            .mean()
            .to_dict(),
            q0=g.qbase.mean(),
            q1=g.qfull.mean(),
            basecut=cutoff(g.xbase.to_numpy()),
            fullcut=cutoff(g.xfull.to_numpy()),
            switches=(g.change != 0).sum(),
            **blocks(g, cols, 3),
            **blocks(g, cols, 6)
        )
        if mode != "linear":
            r = ref.loc[(mode, fam, h)]
            np.testing.assert_allclose(
                [res["delta"], res["delta_3_lo"], res["delta_6_hi"], res["xfull"]],
                [r.delta, r.delta_3_lo, r.delta_6_hi, r.vs_forward],
                atol=1e-10,
                rtol=0,
            )
        summary.append(res)
        for side, m in g.groupby("qbase"):
            assert (m.change.abs() == (m.change != 0).astype(int)).all()
            flows.append(
                dict(
                    **ids,
                    q0=side,
                    n=len(m),
                    moved=m.change.ne(0).sum(),
                    effect=m.delta.sum() / len(g),
                    mix=m.mix.sum() / len(g),
                    placement=m.placement.sum() / len(g)
                )
            )
        for sample, z in [("test", g), ("dropOct", g[g.period.astype(str) != "2022-10"])]:
            x = z[["xbase", "xfull"]].to_numpy()
            for a in [0.0, 0.01, 0.025, 0.05, 0.10]:
                b, t = risk(x, a)
                assert np.all([b, t] >= x.mean(0) - 1e-10)
                risks.append(
                    dict(
                        **ids,
                        sample=sample,
                        a=a,
                        base=b,
                        full=t,
                        diff=t - b,
                        **ce_intervals(z, a, 3),
                        **ce_intervals(z, a, 6)
                    )
                )
            if sample == "test":
                for a in np.linspace(0, 0.10, 101):
                    b, t = risk(x, a)
                    curves.append(dict(**ids, a=a, base=b, full=t, diff=t - b))
    table = pd.DataFrame(summary)
    risk_table = pd.DataFrame(risks)
    np.testing.assert_allclose(table.delta, table.mix + table.placement, atol=1e-12)
    np.testing.assert_allclose(
        table.delta, risk_table.query("sample=='test' and a==0")["diff"], atol=1e-12
    )
    table.to_csv(RESULTS / "effects.csv", index=False)
    pd.DataFrame(flows).to_csv(RESULTS / "direction.csv", index=False)
    risk_table.to_csv(RESULTS / "risk.csv", index=False)
    pd.DataFrame(curves).to_csv(RESULTS / "curves.csv", index=False)
    return table
