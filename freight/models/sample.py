import numpy as np

from freight.inputs.panel import panel
from freight.inputs.quotes import TARIFF

MARKETS = sorted(set(TARIFF) - {"Lower Ohio"})
EXTENDED = ("seven_alternate", "seven_official")
DELAYS = {"delayed": 12, "late": 19}
SENSITIVITY = (*DELAYS, "rolling", "no_gauges", "local_lock", "older_counts")


def sample(mode, horizon):
    ohio = 4.46 if mode == "seven_alternate" else TARIFF["Lower Ohio"]
    d, base, counts = panel(DELAYS.get(mode, 5), ohio)
    if mode not in EXTENDED:
        d = d[d.location != "Lower Ohio"]
        base = [c for c in base if c != "market_Lower Ohio"]
    d = d[d.horizon == horizon].sort_values(["decision_at", "location"]).copy()
    if mode == "curve":
        base = [c for c in base if not c.startswith(("flow_", "fuel_", "hydro_"))]
    elif mode == "no_gauges":
        base = [c for c in base if not c.startswith("hydro_")]
    elif mode == "local_lock":
        counts = []
        for suffix in ("log", "change4", "anomaly13", "lag2", "lag8"):
            name = "local_" + suffix
            d[name] = np.where(
                d.location.eq("Cincinnati"),
                d["empty_ohio_up_empty_" + suffix],
                d["empty_miss_up_empty_" + suffix],
            )
            counts.append(name)
    elif mode == "older_counts":
        # The lag is measured in eligible quotes, not calendar weeks.
        d[counts] = d.groupby("location")[counts].shift(52)
    if mode in ("spread", "fixed_spread"):
        d["basis"] = d.target - d.forward
    test = d[d.split == "test"]
    if mode in MARKETS:
        test = test[test.location == mode]
        d = d[d.location != mode]
        assert d.location.nunique() == 5 and set(d.location).isdisjoint(test.location)
    assert set(base).isdisjoint(counts)
    return d, test, {"base": base, "full": base + counts}
