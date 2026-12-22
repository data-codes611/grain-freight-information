import numpy as np
import pandas as pd

from freight import RESULTS
from freight.inputs.panel import panel
from freight.models.linear import linear_forecast

from .regression import fit, wald


def prices():
    rows, terms, forecasts = [], [], []
    for release in [5, 12, 19]:
        d = panel(release)[0]
        d = d[d.location != "Lower Ohio"].copy()
        d["month"] = d.delivery_start.dt.month
        d["constant"] = 1.0
        assert d.row_id.is_unique
        for h, sub in d.groupby("horizon"):
            if release == 5:
                forecasts.extend(linear_forecast(sub))
            for period, mask in {
                "pre": sub.split != "test",
                "test": sub.split == "test",
                "dropOct": (sub.split == "test") & (sub.period.astype(str) != "2022-10"),
            }.items():
                z = sub[mask].copy()
                if period == "test":
                    assert len(z) == {1: 1690, 3: 1718}[h]
                for signal in ["anomaly13", "log"]:
                    names = [f"empty_{k}_up_empty_{signal}" for k in ["ark", "miss", "ohio"]]
                    keep = ["constant", "forward", "s", "days_to_delivery"]
                    x = z.dropna(subset=names + keep).copy()
                    assert (x.empty_available_at <= x.decision_at).all()
                    controls = pd.get_dummies(
                        x[["location", "month"]].astype(str), drop_first=True, dtype=float
                    )
                    design = pd.concat([x[keep], controls, x[names]], axis=1)
                    spot = x.target.to_numpy()
                    spread = spot - x.forward.to_numpy()
                    for lag in [3, 6]:
                        key = dict(release=release, h=h, sample=period, signal=signal, lag=lag)
                        b0, v0, r0 = fit(x[["constant", "forward"]], spot, x.period, lag)
                        b, v, r = fit(design, spread, x.period, lag)
                        _, _, rc = fit(design.drop(columns=names), spread, x.period, lag)
                        w0, p0 = wald(b0, v0, ["constant", "forward"], [0, 1])
                        w, p = wald(b, v, names, 0.0)
                        rows.append(
                            dict(
                                **key,
                                n=len(x),
                                lost=len(z) - len(x),
                                months=x.period.nunique(),
                                alpha=b0.constant,
                                beta=b0.forward,
                                alpha_se=np.sqrt(v0.iloc[0, 0]),
                                beta_se=np.sqrt(v0.iloc[1, 1]),
                                wcal=w0,
                                pcal=p0,
                                cal_r2=r0,
                                r2_controls=rc,
                                r2=r,
                                partial=(r - rc) / (1 - rc),
                                w=w,
                                p=p,
                                ark=b[names[0]],
                                miss=b[names[1]],
                                ohio=b[names[2]],
                            )
                        )
                        for label, co, vc in [("calibration", b0, v0), ("spread", b, v)]:
                            for t in co.index:
                                terms.append(
                                    dict(
                                        **key,
                                        reg=label,
                                        term=t,
                                        coef=co[t],
                                        se=np.sqrt(vc.loc[t, t]),
                                    )
                                )
    result = pd.DataFrame(rows)
    f = pd.concat(forecasts, ignore_index=True)
    assert len(f) == 3408 and f.row_id.is_unique
    f["mode"], f["family"] = "linear", "ols"
    f["change"], f["delta"] = f.qfull - f.qbase, f.cfull - f.cbase
    f.to_parquet(RESULTS / "linear.parquet", index=False)
    result.to_csv(RESULTS / "price_tests.csv", index=False)
    pd.DataFrame(terms).to_csv(RESULTS / "coefficients.csv", index=False)
    return f
