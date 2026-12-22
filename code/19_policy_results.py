"""Matched costs, switch accounting and dependence checks. All amounts are USD per short ton."""
from common import ROOT, np, cvar
from paired import blocks
import pandas as pd
out = ROOT/"revision"
tables = ROOT/"outputs/tables"
d = pd.read_parquet(ROOT/"data/processed/panel_lag5.parquet")
d = d[d.location!="Lower Ohio"].copy()
d["diff"] = d.target-d.forward
d["month"] = d.delivery_start.dt.month
q = pd.read_csv(out/"quote_audit.csv",parse_dates=["date","decision_at"])
q["year"] = q.date.dt.year
q["month"] = q.period.str[-2:].astype(int)
q["season"] = np.nan
keys = ["location","horizon"]
for cut, x in q.groupby(q.decision_at.dt.to_period("Q").dt.start_time):
    tr = d[d.mature_at<cut]
    assert tr.mature_at.max()<x.decision_at.min()
    g = tr.groupby(keys+["month"])["diff"].mean()
    s = x.join(g,on=keys+["month"]).join(tr.groupby(keys)["diff"].mean().rename("fallback"),on=keys)
    q.loc[x.index,"season"] = s["diff"].fillna(s.fallback)
assert q.season.notna().all()
q["seasonal"] = np.where(q.season>0,q.forward,q.target)
p = pd.read_parquet(out/"new_predictions.parquet")
p["mode"] = p["mode"].mask(p["mode"]==p.location,"transfer")
p = p.merge(q,on=["row_id","location","horizon","period"],validate="m:1",suffixes=("","_raw"))
for col in ["target","forward"]:
    np.testing.assert_allclose(p[col],p[col+"_raw"],rtol=0,atol=1e-10)
for v in ["base","full"]:
    p["q"+v]=(p[v]>p.forward).astype(int)
    p["c"+v]=np.where(p["q"+v],p.forward,p.target)
    p["mae"+v]=(p[v]-p.target).abs()
p["change"]=p.qfull-p.qbase
p["delta"]=p.cfull-p.cbase
p["vs_forward"]=p.cfull-p.forward
p["vs_season"]=p.cfull-p.seasonal
p["first_delta"]=p.change*(p.forward-p["first"])
p["last_delta"]=p.change*(p.forward-p["last"])
np.testing.assert_allclose(p.delta,p.change*(p.forward-p.target),atol=1e-10)
assert p.groupby(["mode","family"]).size().eq(len(q)).all() and len(p)==len(q)*12
assert not p.duplicated(["row_id","mode","family"]).any()
p.to_parquet(out/"decisions.parquet",index=False)

summary=[]; drops=[]; contrasts=[]; cells=[]
for (mode,h,fam),z in p.groupby(["mode","horizon","family"]):
    for region,x in [("ALL",z),*z.groupby("location")]:
        ids=dict(mode=mode,h=h,model=fam,region=region)
        gain=(-x.delta.clip(upper=0)).mean()
        loss=x.delta.clip(lower=0).mean()
        ch=x.change.ne(0)
        assert abs(loss-gain-x.delta.mean())<1e-10
        r=dict(**ids,n=len(x),months=x.period.nunique(),switches=ch.sum(),to_forward=x.change.gt(0).sum(),
               to_spot=x.change.lt(0).sum(),wins=(x.delta<0).sum(),saved=gain,added=loss,
               qbase=x.qbase.mean(),qfull=x.qfull.mean(),per_switch=x.delta[ch].mean(),
               to_forward_cost=x.delta.where(x.change==1,0).mean(),to_spot_cost=x.delta.where(x.change==-1,0).mean())
        for c in ["cbase","cfull","maebase","maefull","delta","target","forward","seasonal","first_delta","last_delta","vs_forward","vs_season"]:
            r[c]=x[c].mean()
        for c in ["target","forward","seasonal","cbase","cfull"]:
            r["tail_"+c]=cvar(x[c])
        for b in (3,6):
            r.update(blocks(x,["delta","vs_forward","vs_season"],b))
        for unit in ["period","year","location"]:
            if x[unit].nunique()<2: continue
            v=x.groupby(unit).delta.agg(["sum","count"])
            v["omit"]=(x.delta.sum()-v["sum"])/(len(x)-v["count"])
            r[unit+"_min"]=v.omit.min()
            r[unit+"_max"]=v.omit.max()
            for key,t in v.iterrows():
                drops.append(dict(**ids,unit=unit,excluded=key,n=t["count"],contribution=t["sum"]/len(x),remaining=t.omit))
        summary.append(r)
    if mode=="pooled":
        m=z.groupby(["period","location"])[["delta","vs_forward","vs_season"]].mean().reset_index()
        m["h"]=h; m["model"]=fam
        cells.append(m)
s=pd.DataFrame(summary)
s.to_csv(out/"comparison.csv",index=False)
pd.DataFrame(drops).to_csv(out/"influence.csv",index=False)
for row in pd.read_csv(tables/"main_paired_v2.csv").query("metric=='cost'").itertuples():
    r=s[(s["mode"]=="pooled")&(s.h==row.horizon)&(s.model==row.family)&(s.region==row.market)].iloc[0]
    np.testing.assert_allclose([r.delta,r[f"delta_{row.block_months}_lo"],r[f"delta_{row.block_months}_hi"]],
                               [row.full_minus_base,row.ci_low,row.ci_high],rtol=0,atol=1e-10)
c=pd.concat(cells)
c=c[c.groupby(["model","period","location"]).h.transform("nunique")==2]
c=c.pivot(index=["model","period","location"],columns="h",values="delta").reset_index()
c.columns=["model","period","location","one","three"]
c["gap"]=c.three-c.one
c.to_csv(out/"matched_cells.csv",index=False)
for fam,x in c.groupby("model"):
    for market,z in [("ALL",x),*x.groupby("location")]:
        cols=["one","three","gap"]
        contrasts.append(dict(model=fam,region=market,n=len(z),months=z.period.nunique(),**z[cols].mean().to_dict(),
                             **blocks(z,cols,3),**blocks(z,cols,6)))
pd.DataFrame(contrasts).to_csv(out/"matched.csv",index=False)
print(s[s.region.isin(["ALL","St. Louis"])][["mode","region","h","model","switches","wins","delta","delta_3_lo","delta_3_hi","vs_forward","vs_season"]].round(3).to_string(index=False))
print(pd.DataFrame(contrasts).query("region=='ALL'").round(3).to_string(index=False))
