import numpy as np
import pandas as pd

from . import read

LOCKS = {
    "Ark Lock 1": "ark",
    "Miss Locks 27": "miss",
    "Ohio Olmsted": "ohio",
    "AK Lock 1": "ark",
    "MS Locks 27": "miss",
    "OH Olmsted": "ohio",
}


def traffic():
    flows = read("river/traffic")
    assert not flows.duplicated(["date", "lock", "direction", "type"]).any()
    flows.loc[flows.barge_count.lt(0), "barge_count"] = np.nan
    flows["key"] = (
        flows.lock.map(LOCKS)
        + "_"
        + flows.direction.str.lower()
        + "_"
        + flows.type.str.lower().str.replace(", ", "_", regex=False)
    )
    pivot = flows.pivot(index="date", columns="key", values="barge_count").sort_index()
    assert all(f"{lock}_up_empty" in pivot for lock in ["ark", "miss", "ohio"])
    empty_cols = [f"{lock}_up_empty" for lock in ["ark", "miss", "ohio"]]
    empty = pd.DataFrame(index=pivot.index)
    for c in empty_cols:
        v = np.log1p(pivot[c])
        empty[c + "_log"] = v
        empty[c + "_change4"] = v.diff(4)
        empty[c + "_anomaly13"] = v - v.shift(1).rolling(13, min_periods=8).mean()
        empty[c + "_lag2"] = v.shift(2)
        empty[c + "_lag8"] = v.shift(8)
    nonempty = pd.DataFrame(index=pivot.index)
    for c in pivot.columns:
        if "empty" not in c:
            nonempty[c + "_log"] = np.log1p(pivot[c])
    grain = read("river/grain")
    grain["branch"] = grain.lock.map(LOCKS)
    selected = (
        grain[grain.branch.notna()]
        .groupby(["date", "branch"])
        .tons.sum()
        .unstack("branch")
        .sort_index()
    )
    grain_feats = np.log1p(selected).add_prefix("tons_")
    nonempty = nonempty.join(grain_feats, how="outer").sort_index()

    return nonempty, empty
