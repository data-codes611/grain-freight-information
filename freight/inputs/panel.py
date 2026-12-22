from functools import lru_cache

import numpy as np
import pandas as pd

from . import read
from .hydrology import gauges
from .quotes import TARIFF, quotes_and_spot
from .traffic import traffic


def asof_features(panel, observations, lag, prefix):
    """Join actual observation availability, never a future-filled observation."""
    d = observations.sort_index().copy()
    d.index.name = "observation_date"
    d = d.reset_index()
    d["available_at"] = d.observation_date + pd.Timedelta(days=lag)
    d = d.rename(
        columns={c: prefix + c for c in d.columns if c not in ["available_at", "observation_date"]}
    )
    d = d.rename(
        columns={
            "observation_date": prefix + "source_date",
            "available_at": prefix + "available_at",
        }
    )
    cols = [c for c in d.columns if c.startswith(prefix)]
    result = pd.merge_asof(
        panel.sort_values("decision_at"),
        d.sort_values(prefix + "available_at"),
        left_on="decision_at",
        right_on=prefix + "available_at",
        direction="backward",
    )
    assert (
        (result[prefix + "available_at"] <= result.decision_at)
        | result[prefix + "available_at"].isna()
    ).all()
    return result, [c for c in cols if not c.endswith(("source_date", "available_at"))]


@lru_cache(maxsize=2)
def build_template(ohio_rate=TARIFF["Lower Ohio"]):
    quotes, monthly, quote_feats, spot = quotes_and_spot(ohio_rate)
    control_feats = quote_feats + [
        "sin1",
        "cos1",
        "sin2",
        "cos2",
        "days_to_delivery",
        "log_forward",
    ]
    base_template = []
    for h in [1, 3]:
        f = "f" + str(h)
        z = quotes.copy()
        z["period"] = z[f + "_period"]
        z = z.merge(monthly, on=["period", "location"], how="left", validate="m:1")
        z = z[z.s.gt(0) & z[f].gt(0) & z.target.gt(0)].copy()
        z["forward"] = z[f]
        z["horizon"] = h
        z["delivery_start"] = z.period.dt.to_timestamp()
        z["delivery_end"] = z.period.dt.to_timestamp(how="end").dt.normalize()
        z["mature_at"] = z.delivery_end + pd.Timedelta(days=7)
        z["decision_at"] = z.date + pd.Timedelta(days=3)
        z["days_to_delivery"] = (z.delivery_start - z.decision_at).dt.days
        z["log_forward"] = np.log(z.forward)
        z = z[z.days_to_delivery.gt(0)].copy()
        z["basis"] = z.target / z.forward - 1
        days = z.decision_at.dt.dayofyear
        for k in [1, 2]:
            z["sin" + str(k)] = np.sin(2 * np.pi * k * days / 365.25)
            z["cos" + str(k)] = np.cos(2 * np.pi * k * days / 365.25)
        base_template.append(z)
    template = pd.concat(base_template, ignore_index=True)
    # Keep quote dates 2006+, and delivery months fully observed at snapshot date.
    template = template[
        (template.date >= "2006-01-01") & (template.mature_at <= "2026-12-12")
    ].copy()
    template["split"] = np.select(
        [template.date < "2016-01-01", template.date < "2020-01-01"],
        ["train", "validation"],
        default="test",
    )
    dummy = pd.get_dummies(template.location, prefix="market", dtype=float)
    template = pd.concat([template, dummy], axis=1)
    control_feats += list(dummy.columns)

    return template, control_feats, spot


@lru_cache(maxsize=1)
def controls():
    nonempty, empty = traffic()
    diesel = read("energy/diesel").set_index("date")[["diesel_price"]].sort_index()
    return nonempty, empty, diesel, gauges()


@lru_cache(maxsize=4)
def panel(lag=5, ohio_rate=TARIFF["Lower Ohio"]):
    template, control_feats, _ = build_template(ohio_rate)
    nonempty, empty, diesel, hydro = controls()
    z = template.copy()
    z, fc = asof_features(z, nonempty, lag, "flow_")
    z, ec = asof_features(z, empty, lag, "empty_")
    z, dc = asof_features(z, diesel, 3, "fuel_")
    z, hc = asof_features(z, hydro, 3, "hydro_")
    b = control_feats + fc + dc + hc
    assert set(b).isdisjoint(ec)
    z["period"] = z.period.astype(str)
    z["row_id"] = z.horizon.astype(str) + "|" + z.location + "|" + z.date.dt.strftime("%Y-%m-%d")
    assert z.row_id.is_unique
    z[b + ec] = z[b + ec].replace([np.inf, -np.inf], np.nan)
    return z, b, ec
