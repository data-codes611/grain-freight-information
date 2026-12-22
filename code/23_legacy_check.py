"""Separate the Lower Ohio conversion change from the change in training markets."""
from common import ROOT, json, np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor
import importlib
ex=importlib.import_module("04_experiments")
cfg=json.loads((ROOT/"data/processed/features.json").read_text())["5"]
out=ROOT/"revision"
tables=ROOT/"outputs/tables"

def fit(pair):
    h,fam=pair
    d=pd.read_parquet(ROOT/"data/processed/panel_lag5.parquet")
    d=d[d.horizon==h].sort_values(["decision_at","location"])
    assert d.location.nunique()==7
    candidates=[]
    for param in ([.1,10,1000] if fam=="ridge" else [7,15]):
        scores=[]
        for v in ("base","full"):
            pred=ex.predict_schedule(d,cfg[v],fam,param,"2016-01-01","2019-01-01",quarterly=False)
            pred=pred[pred.mature_at<"2020-01-01"]
            scores.append((pred.pred_basis-pred.basis).abs().mean())
        candidates.append((np.mean(scores),param))
    par=min(candidates)[1]
    pred=[]
    for v in ("base","full"):
        p=ex.predict_schedule(d,cfg[v],fam,par,"2020-01-01","2026-10-01")
        p["family"]=fam
        p["variant"]=v
        p["param"]=par
        pred.append(p)
    print("seven corrected",h,fam,par,flush=True)
    return pd.concat(pred,ignore_index=True)

if __name__=="__main__":
    with ProcessPoolExecutor(max_workers=3) as pool:
        z=pd.concat(list(pool.map(fit,[(h,f) for h in [1,3] for f in ["ridge","hgb"]])),ignore_index=True)
    z.to_parquet(out/"legacy_corrected_predictions.parquet",index=False)
    rows=[]
    for version,p in [("v1",pd.read_parquet(tables/"predictions_v1.parquet")),("corrected",z),
                      ("v2",pd.read_parquet(tables/"predictions_v2.parquet"))]:
        p=p[p.split=="test"].copy()
        p["cost"]=np.where(p.pred_spot>p.forward,p.forward,p.target)
        for (h,f),g in p.groupby(["horizon","family"]):
            for sample,a in [("common six",g[g.location!="Lower Ohio"]),("St. Louis",g[g.location=="St. Louis"]),("all fitted",g)]:
                t=a.pivot(index=["row_id","period"],columns="variant",values="cost").reset_index()
                assert t[["base","full"]].notna().all().all()
                avg,lo,hi=ex.pair_ci(t.period,t.full,t.base)
                rows.append([version,sample,h,f,len(t),avg,lo,hi])
    r=pd.DataFrame(rows,columns=["training","scoring","h","family","n","change","lo","hi"])
    r.to_csv(out/"market_definition.csv",index=False)
    print(r[r.family=="hgb"].round(4).to_string(index=False))
