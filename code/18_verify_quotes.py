"""Independent unit, timing and source checks for the recorded outcomes."""
from common import ROOT, np, json, sha256
import pandas as pd
import pymupdf
import calendar

out = ROOT / "revision"
data = ROOT / "data"
reports = ROOT / "outputs/tables"
raw = data / "raw"
manifest = json.loads((data/"manifest.json").read_text("utf-8"))
for record in manifest:
    assert sha256(raw/record["file"]) == record["sha256"]
tariff = {"Twin Cities":6.19,"Mid-Mississippi":5.32,"Lower Illinois":4.64,
          "St. Louis":3.99,"Cincinnati":4.69,"Cairo-Memphis":3.14}
rates = {}
for h, dataset in [(0,"deqi-uken"),(1,"svms-9yya"),(3,"uuhv-5etw")]:
    r = pd.read_csv(raw/(dataset+".csv"),parse_dates=["date"])
    r = r[r.location.isin(tariff)].copy()
    r["period"] = (r.date.dt.to_period("M") + h).astype(str)
    if h:
        assert (r.period.str[-2:].astype(int) == r.rate_month).all()
    r["usd"] = r.rate * r.location.map(tariff) / 100
    assert not r.duplicated(["date","location"]).any()
    rates[h] = r.sort_values("date")
# Read the printed rows and preserve missing entries. The 2022 edition has an extra column.
checks = []
issues = json.loads((reports/"archive_check_manifest.json").read_text())
extra = json.loads((out/"weekly/issues.json").read_text())
dates = ["2022-10-11","2025-08-19","2026-11-17","2022-07-26","2022-09-06","2022-10-04","2022-10-18","2022-10-25"]
for issue, date in zip(issues+extra, dates, strict=True):
    file = (raw/"archive_checks" if issue in issues else out/"weekly") / issue["file"]
    assert sha256(file) == issue["sha256"]
    with pymupdf.open(file) as pdf:
        page = pdf[issue["page"]-1].get_text().split("Table 9")[-1]
    lines = [s.strip() for s in page.splitlines()]
    t = pd.Timestamp(date)
    markets = list(tariff)
    if t.year == 2022:
        markets.insert(5,"Lower Ohio")
    for h, df in rates.items():
        key = calendar.month_name[(t.month+h-1)%12+1] if h else f"{t.month}/{t.day}/{t.year}"
        i = lines.index(key) + 1
        for pos, m in enumerate(markets):
            if m not in tariff:
                continue
            val = lines[i+pos]
            a = np.nan if val in ["-","n/a"] else float(val)
            b = df.loc[(df.date==t)&(df.location==m),"rate"].item()
            assert (pd.isna(a) and pd.isna(b)) or abs(a-b)<=.50001, (m,t,a,b)
            checks.append([issue["file"],issue["page"],date,m,h,a,b,b-a])
check = pd.DataFrame(checks,columns=["issue","page","date","location","horizon","printed","raw","difference"])
check.to_csv(out/"published_quotes.csv",index=False)
assert len(check) == 144 and check.raw.count() == 131
s = rates[0].groupby(["location","period"]).usd.agg(["mean","count","first","last"]).reset_index()
d = pd.read_parquet(data/"processed/panel_lag5.parquet")
d = d[d.location.isin(tariff)].copy()
f = pd.concat([rates[h].assign(horizon=h) for h in (1,3)])
a = d.merge(f[["date","location","horizon","period","usd"]],on=["date","location","horizon","period"],validate="1:1")
a = a.merge(s,on=["location","period"],validate="m:1")
assert len(a) == len(d) and a["count"].min()>=2 and (a["count"]==a.n_spot).all()
np.testing.assert_allclose(a["mean"],a.target,rtol=0,atol=1e-10)
np.testing.assert_allclose(a.usd,a.forward,rtol=0,atol=1e-10)
assert (a.decision_at == a.date+pd.Timedelta(days=3)).all()
assert (a.mature_at == a.delivery_end+pd.Timedelta(days=7)).all()
assert (a.decision_at < a.delivery_start).all()
assert (a.mature_at <= "2026-12-12").all()
bars = pd.read_csv(raw/"w6ip-grsn.csv",parse_dates=["date"])
bars = bars[(bars.direction=="Up") & (bars.type=="Empty")].pivot(index="date",columns="lock",values="barge_count").sort_index()
for lag in (5,12,19):
    q = pd.read_parquet(data/f"processed/panel_lag{lag}.parquet")
    q = q[q.location.isin(tariff)]
    assert set(q.row_id)==set(a.row_id)
    for src,delay in [("empty",lag),("flow",lag),("fuel",3),("hydro",3)]:
        stamp=q[src+"_source_date"]+pd.Timedelta(days=delay)
        assert (stamp==q[src+"_available_at"]).all() and (stamp<=q.decision_at).all()
    idx=bars.index.searchsorted(q.decision_at-pd.Timedelta(days=lag),side="right")-1
    assert (idx>=0).all() and (q.empty_source_date==bars.index[idx]).all()
    for lock,key in [("Miss Locks 27","miss"),("Ohio Olmsted","ohio"),("Ark Lock 1","ark")]:
        level=np.log1p(bars[lock])
        for name, values in dict(log=level,change4=level.diff(4),anomaly13=level-level.shift(1).rolling(13,min_periods=8).mean(),
                                 lag2=level.shift(2),lag8=level.shift(8)).items():
            np.testing.assert_allclose(q[f"empty_{key}_up_empty_{name}"],values.iloc[idx],rtol=0,atol=1e-10,equal_nan=True)
test = a[a.split=="test"]
assert test.row_id.nunique()==len(test)==3408
test[["row_id","date","location","horizon","period","forward","target","count","first","last","empty_source_date","decision_at"]].sort_values("row_id").to_csv(out/"quote_audit.csv",index=False)
res = dict(raw_hashes=len(manifest),printed=int(check.raw.count()),missing=int(check.raw.isna().sum()),rows_checked=len(a),test=len(test),
           lag_panels=3,return_features=15,latest_delivery=a.period.max(),max_price_difference=float((a["mean"]-a.target).abs().max()))
print(res)
(out/"audit.json").write_text(json.dumps(res,indent=2))
