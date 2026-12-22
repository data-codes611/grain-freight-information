"""Source-driven six-market amendment; retains all v1 outputs and identical holdout years."""
from common import *
import importlib.util, time
import pandas as pd
spec=importlib.util.spec_from_file_location("experiments",ROOT/"code/04_experiments.py")
ex=importlib.util.module_from_spec(spec);spec.loader.exec_module(ex)

def panel(lag):
    z=pd.read_parquet(ROOT/f"data/processed/panel_lag{lag}.parquet")
    # Published 2025/2026 Table 9 has six market assessments. Legacy Lower Ohio is archived, not deleted.
    return z[z.location.ne("Lower Ohio")].sort_values(["decision_at","location"]).copy()

def main():
    begin=time.perf_counter()
    cfg=json.loads((ROOT/"data/processed/features.json").read_text(encoding="utf-8"))
    cfg={lag:{key:[c for c in cols if c!="market_Lower Ohio"] for key,cols in value.items()} for lag,value in cfg.items()}
    d=panel(5);chosen={};tuning=[];allp=[]
    for h in [1,3]:
        dh=d[d.horizon==h]
        for fam,grid in [("ridge",[.1,10,1000]),("hgb",[7,15])]:
            candidates=[]
            for parameter in grid:
                losses=[]
                for variant in ["base","full"]:
                    p=ex.predict_schedule(dh,cfg["5"][variant],fam,parameter,"2016-01-01","2019-01-01",quarterly=False)
                    p=p[p.mature_at<"2020-01-01"]
                    loss=float(np.abs(p.pred_basis-p.basis).mean());losses.append(loss)
                    tuning.append(dict(horizon=h,family=fam,variant=variant,parameter=parameter,validation_mae_basis=loss))
                candidates.append((np.mean(losses),parameter))
            parameter=min(candidates)[1];chosen[f"{h}_{fam}"]=parameter
            print("V2 CHOSEN",h,fam,parameter,flush=True)
            for variant in ["base","full"]:
                p=ex.predict_schedule(dh,cfg["5"][variant],fam,parameter,"2016-01-01","2026-10-01")
                p["family"]=fam;p["variant"]=variant;p["tag"]="six_markets";allp.append(p)
    pred=pd.concat(allp,ignore_index=True)
    pred.to_parquet(ROOT/"outputs/tables/predictions_v2.parquet",index=False)
    pd.DataFrame(tuning).to_csv(ROOT/"outputs/tables/tuning_v2.csv",index=False)
    save_json("outputs/tables/chosen_v2.json",chosen)
    ex.evaluate(pred,"main","v2")
    robust=[]
    for tag,lag,base,full,rolling in [
        ("lag12",12,"base","full",False),("lag19",19,"base","full",False),
        ("rolling10y",5,"base","full",True),("no_hydrology",5,"no_hydro","no_hydro_full",False),
        ("matched_returns",5,"base","matched",False),("year_old_returns",5,"base","old",False)]:
        dr=panel(lag);cc=cfg[str(lag)].copy()
        if full=="matched":
            extra=[]
            for suffix in ["log","change4","anomaly13","lag2","lag8"]:
                col="matched_"+suffix
                dr[col]=np.where(dr.location.eq("Cincinnati"),dr["empty_ohio_up_empty_"+suffix],dr["empty_miss_up_empty_"+suffix])
                extra.append(col)
            cc["matched"]=cc["base"]+extra
        if full=="old":
            # shortcut: 52 valid quote rows approximate a year; use calendar as-of lags for exact annual effects.
            extra=[]
            for col in cc["return_features"]:
                old="old_"+col
                dr[old]=dr.groupby(["horizon","location"])[col].shift(52);extra.append(old)
            cc["old"]=cc["base"]+extra
        for h in [1,3]:
            for variant,fs in [("base",base),("full",full)]:
                if variant=="base" and tag in ["matched_returns","year_old_returns"]:
                    p=pred[(pred.family=="hgb")&(pred.variant=="base")&(pred.horizon==h)&(pred.split=="test")].copy()
                else:
                    p=ex.predict_schedule(dr[dr.horizon==h],cc[fs],"hgb",chosen[f"{h}_hgb"],
                                         "2020-01-01","2026-10-01",rolling=rolling)
                p["family"]="hgb";p["variant"]=variant;p["tag"]=tag;robust.append(p)
        print("V2 ROBUST",tag,flush=True)
    single=[]
    for h in [1,3]:
        dh=d[(d.horizon==h)&d.location.eq("St. Louis")]
        for family in ["ridge","hgb"]:
            for variant in ["base","full"]:
                p=ex.predict_schedule(dh,cfg["5"][variant],family,chosen[f"{h}_{family}"],
                                     "2016-01-01","2026-10-01")
                p["family"]=family;p["variant"]=variant;p["tag"]="single_market";single.append(p)
    single=pd.concat(single,ignore_index=True)
    single.to_parquet(ROOT/"outputs/tables/single_market_predictions_v2.parquet",index=False)
    ex.evaluate(single,"single_market","v2")
    rob=pd.concat(robust,ignore_index=True)
    rob.to_parquet(ROOT/"outputs/tables/robust_predictions_v2.parquet",index=False)
    ex.evaluate(rob,"robust","v2")
    # Fixed quote-calendar sensitivity, no result-dependent choice of a particular week.
    mid=pred[pred.date.dt.day.le(15)].copy()
    chosen_dates=mid.groupby(["horizon","location",mid.date.dt.to_period("M")]).date.transform("max")
    mid=mid[mid.date.eq(chosen_dates)]
    ex.evaluate(mid,"mid_month","v2")
    ex.calibration_and_risk(pred,"v2")
    save_json("outputs/tables/experiment_runtime_v2.json",{"seconds":time.perf_counter()-begin,
              "seed":SEED,"rows_test":int(pred.split.eq("test").sum()),"source_amendment":"six current published assessments; legacy Lower Ohio retained in v1"})
    print("V2 DONE",round(time.perf_counter()-begin,1),flush=True)
if __name__=="__main__":main()

