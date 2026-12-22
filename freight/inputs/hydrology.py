import json

import numpy as np
import pandas as pd

from freight import DATA


def gauges():
    hydro_raw = json.loads((DATA / "river/gauges.json").read_text(encoding="utf-8"))
    hydro_list = []
    for ts in hydro_raw.get("value", {}).get("timeSeries", []):
        code = ts["variable"]["variableCode"][0]["value"]
        site = ts["sourceInfo"]["siteCode"][0]["value"]
        records = [x for block in ts["values"] for x in block["value"]]
        if not records:
            continue
        z = pd.DataFrame(records)
        z["date"] = pd.to_datetime(z.dateTime.str[:10])
        z["v"] = pd.to_numeric(z.value, errors="coerce")
        z.loc[z.v <= -99999, "v"] = np.nan
        col = "river_" + site + "_" + code
        series = z.groupby("date").v.mean()
        if code == "00060":
            series = np.log(series.where(series > 0))
        hydro_list.append(series.rename(col))
    assert hydro_list, "Official hydrological control acquisition failed."
    hydro = pd.concat(hydro_list, axis=1).sort_index()
    hydro = hydro.assign(**{c + "_change7": hydro[c].diff(7) for c in hydro.columns})
    return hydro
