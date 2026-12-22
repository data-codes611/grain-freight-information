"""Reconcile markets, delivery months and availability times; construct leakage-checked panels."""
from common import *
import pandas as pd

TARIFF = {"Twin Cities":6.19, "Mid-Mississippi":5.32, "Lower Illinois":4.64,
          "St. Louis":3.99, "Cincinnati":4.69, "Lower Ohio":4.04, "Cairo-Memphis":3.14}
LOCKS = {"Ark Lock 1":"ark", "Miss Locks 27":"miss", "Ohio Olmsted":"ohio",
         "AK Lock 1":"ark", "MS Locks 27":"miss", "OH Olmsted":"ohio"}

def read(ident):
    d = pd.read_csv(ROOT / "data/raw" / (ident+".csv"))
    d["date"] = pd.to_datetime(d.date)
    return d

def asof_features(panel, observations, lag, prefix):
    """Join actual observation availability, never a future-filled observation."""
    d = observations.sort_index().copy()
    d.index.name = "observation_date"
    d = d.reset_index()
    d["available_at"] = d.observation_date + pd.Timedelta(days=lag)
    d = d.rename(columns={c:prefix+c for c in d.columns if c not in ["available_at","observation_date"]})
    d = d.rename(columns={"observation_date":prefix+"source_date", "available_at":prefix+"available_at"})
    cols = [c for c in d.columns if c.startswith(prefix)]
    result = pd.merge_asof(panel.sort_values("decision_at"), d.sort_values(prefix+"available_at"),
                           left_on="decision_at", right_on=prefix+"available_at", direction="backward")
    assert ((result[prefix+"available_at"] <= result.decision_at) | result[prefix+"available_at"].isna()).all()
    return result, [c for c in cols if not c.endswith(("source_date","available_at"))]

def main():
    audit = {}
    spot = read("deqi-uken")
    assert set(spot.location).issubset(TARIFF), "Unknown market must be reconciled explicitly."
    assert not spot.duplicated(["date","location"]).any()
    spot["s"] = pd.to_numeric(spot.rate, errors="coerce") * spot.location.map(TARIFF) / 100
    spot["period"] = spot.date.dt.to_period("M")
    monthly = spot.groupby(["period","location"]).agg(target=("s","mean"), n_spot=("s","count")).reset_index()
    monthly = monthly[monthly.n_spot >= 2]
    quotes = spot[["date","location","s"]].copy()
    feature_price = []
    for label, ident in [("f1","svms-9yya"),("f3","uuhv-5etw")]:
        d = read(ident)
        assert not d.duplicated(["date","location"]).any()
        d["delivery_month"] = pd.to_numeric(d.rate_month, errors="raise").astype(int)
        assert d.delivery_month.between(1,12).all()
        d[label] = pd.to_numeric(d.rate, errors="coerce") * d.location.map(TARIFF)/100
        offset = (d.delivery_month-d.date.dt.month) % 12
        offset = offset.where(offset > 0,12)
        d[label+"_period"] = pd.PeriodIndex(d.date, freq="M") + offset.to_numpy()
        audit[label+"_month_offsets"] = {str(k):int(v) for k,v in offset.value_counts().items()}
        quotes = quotes.merge(d[["date","location",label,label+"_period"]], on=["date","location"], how="left",validate="1:1")
    quotes = quotes.sort_values(["location","date"])
    quotes["log_spot"] = np.log(quotes.s)
    for lag in [1,4,13,52]:
        col = "spot_change_"+str(lag)
        quotes[col] = quotes.groupby("location").log_spot.diff(lag)
        feature_price.append(col)
    for lag in [1,4]:
        col = "spot_lag_"+str(lag)
        quotes[col] = quotes.groupby("location").s.shift(lag)
        feature_price.append(col)
    quotes["f1_spot"] = quotes.f1/quotes.s-1
    quotes["f3_spot"] = quotes.f3/quotes.s-1
    quotes["term_slope"] = quotes.f3/quotes.f1-1
    quote_feats = ["log_spot","f1_spot","f3_spot","term_slope"]+feature_price
    flows = read("w6ip-grsn")
    assert not flows.duplicated(["date","lock","direction","type"]).any()
    bad_counts = flows[flows.barge_count.lt(0)].copy()
    bad_counts.to_csv(ROOT/"outputs/tables/invalid_negative_counts.csv",index=False)
    audit["invalid_negative_count_records"] = bad_counts.to_dict("records")
    flows.loc[flows.barge_count.lt(0),"barge_count"] = np.nan
    audit["flow_types"] = flows.groupby(["direction","type"]).size().to_dict().__str__()
    flows["key"] = flows.lock.map(LOCKS)+"_"+flows.direction.str.lower()+"_"+flows.type.str.lower().str.replace(", ","_",regex=False)
    pivot = flows.pivot(index="date",columns="key",values="barge_count").sort_index()
    assert all(f"{lock}_up_empty" in pivot for lock in ["ark","miss","ohio"])
    empty_cols = [f"{lock}_up_empty" for lock in ["ark","miss","ohio"]]
    empty = pd.DataFrame(index=pivot.index)
    for c in empty_cols:
        v = np.log1p(pivot[c])
        empty[c+"_log"] = v
        empty[c+"_change4"] = v.diff(4)
        empty[c+"_anomaly13"] = v-v.shift(1).rolling(13,min_periods=8).mean()
        empty[c+"_lag2"] = v.shift(2)
        empty[c+"_lag8"] = v.shift(8)
    nonempty = pd.DataFrame(index=pivot.index)
    for c in pivot.columns:
        if "empty" not in c:
            nonempty[c+"_log"] = np.log1p(pivot[c])
    grain = read("n4pw-9ygw")
    grain["branch"] = grain.lock.map(LOCKS)
    selected = grain[grain.branch.notna()].groupby(["date","branch"]).tons.sum().unstack("branch").sort_index()
    # These three tributary observations are kept separately, not added as unique fleet assets.
    grain_feats = np.log1p(selected).add_prefix("tons_")
    nonempty = nonempty.join(grain_feats, how="outer").sort_index()
    diesel = read("x88w-atzp").set_index("date")[["diesel_price"]].sort_index()
    hydro_raw = json.loads((ROOT/"data/raw/usgs_daily.json").read_text(encoding="utf-8"))
    hydro_list = []
    hydro_info = []
    for ts in hydro_raw.get("value",{}).get("timeSeries",[]):
        code = ts["variable"]["variableCode"][0]["value"]
        site = ts["sourceInfo"]["siteCode"][0]["value"]
        records = [x for block in ts["values"] for x in block["value"]]
        if not records:
            continue
        z = pd.DataFrame(records)
        z["date"] = pd.to_datetime(z.dateTime.str[:10])
        z["v"] = pd.to_numeric(z.value,errors="coerce")
        z.loc[z.v <= -99999,"v"] = np.nan
        col = "river_"+site+"_"+code
        series = z.groupby("date").v.mean()
        if code == "00060":
            series = np.log(series.where(series > 0))
        hydro_list.append(series.rename(col))
        hydro_info.append({"site":site,"parameter":code,"description":ts["variable"].get("variableDescription"),
                           "n":int(series.notna().sum()),"min":str(series.index.min()),"max":str(series.index.max())})
    assert hydro_list, "Official hydrological control acquisition failed."
    hydro = pd.concat(hydro_list,axis=1).sort_index()
    hydro = hydro.assign(**{c+"_change7":hydro[c].diff(7) for c in hydro.columns})
    audit["hydrology"] = hydro_info
    control_feats = quote_feats + ["sin1","cos1","sin2","cos2","days_to_delivery","log_forward"]
    base_template = []
    for h in [1,3]:
        f = "f"+str(h)
        z = quotes.copy()
        z["period"] = z[f+"_period"]
        z = z.merge(monthly,on=["period","location"],how="left",validate="m:1")
        z = z[z.s.gt(0) & z[f].gt(0) & z.target.gt(0)].copy()
        z["forward"] = z[f]
        z["horizon"] = h
        z["delivery_start"] = z.period.dt.to_timestamp()
        z["delivery_end"] = z.period.dt.to_timestamp(how="end").dt.normalize()
        z["mature_at"] = z.delivery_end + pd.Timedelta(days=7)
        z["decision_at"] = z.date + pd.Timedelta(days=3)
        z["days_to_delivery"] = (z.delivery_start-z.decision_at).dt.days
        z["log_forward"] = np.log(z.forward)
        audit[f+"_excluded_delivery_started"] = int(z.days_to_delivery.le(0).sum())
        z = z[z.days_to_delivery.gt(0)].copy()
        z["basis"] = z.target/z.forward-1
        days = z.decision_at.dt.dayofyear
        for k in [1,2]:
            z["sin"+str(k)] = np.sin(2*np.pi*k*days/365.25)
            z["cos"+str(k)] = np.cos(2*np.pi*k*days/365.25)
        base_template.append(z)
    template = pd.concat(base_template,ignore_index=True)
    # Keep quote dates 2006+, and delivery months fully observed at snapshot date.
    template = template[(template.date >= "2006-01-01") & (template.mature_at <= "2026-12-12")].copy()
    template["split"] = np.select([template.date < "2016-01-01", template.date < "2020-01-01"],["train","validation"],default="test")
    dummy = pd.get_dummies(template.location,prefix="market",dtype=float)
    template = pd.concat([template,dummy],axis=1)
    control_feats += list(dummy.columns)
    datasets = {}
    for lag in [5,12,19]:
        z = template.copy()
        z, fc = asof_features(z,nonempty,lag,"flow_")
        z, ec = asof_features(z,empty,lag,"empty_")
        z, dc = asof_features(z,diesel,3,"fuel_")
        z, hc = asof_features(z,hydro,3,"hydro_")
        b = control_feats+fc+dc+hc
        assert set(b).isdisjoint(ec)
        z["period"] = z.period.astype(str)
        z["row_id"] = z.horizon.astype(str)+"|"+z.location+"|"+z.date.dt.strftime("%Y-%m-%d")
        assert z.row_id.is_unique
        assert np.isfinite(z[b+ec].select_dtypes("number").replace([np.inf,-np.inf],np.nan).fillna(0)).all().all()
        z[b+ec] = z[b+ec].replace([np.inf,-np.inf],np.nan)
        z.to_parquet(ROOT/f"data/processed/panel_lag{lag}.parquet",index=False)
        datasets[str(lag)] = {"base":b,"full":b+ec,"return_features":ec,
                             "no_hydro":[c for c in b if not c.startswith("hydro_")],
                             "no_hydro_full":[c for c in b+ec if not c.startswith("hydro_")]}
        if lag == 5:
            audit["rows"] = z.groupby(["horizon","split","location"]).size().reset_index(name="n").to_dict("records")
            audit["missing"] = z[b+ec].isna().mean().to_dict()
            audit["total_panel_rows"] = len(z)
            audit["memory_mb"] = float(z.memory_usage(deep=True).sum()/1e6)
    save_json("data/processed/features.json",datasets)
    save_json("outputs/tables/data_audit.json",audit)
    spot.to_csv(ROOT/"data/processed/spot_series.csv",index=False)
    pivot.to_csv(ROOT/"data/processed/flow_series.csv")
    print("PANELS",audit["total_panel_rows"],"memory_MB",round(audit["memory_mb"],2),flush=True)
if __name__ == "__main__":
    main()

