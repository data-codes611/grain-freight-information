"""Chronological prediction and quoted-rate procurement; no random train/test split."""
from common import *
import sys, time, warnings
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

def estimator(family, parameter):
    imputer=SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)
    if family=="ridge":
        return make_pipeline(imputer,StandardScaler(),Ridge(alpha=float(parameter)))
    return make_pipeline(imputer,HistGradientBoostingRegressor(
        max_iter=120,max_leaf_nodes=int(parameter),min_samples_leaf=35,
        learning_rate=.05,l2_regularization=10,random_state=SEED,early_stopping=False))

def predict_schedule(data,features,family,parameter,start,end,quarterly=True,rolling=False):
    pieces=[]
    cuts=pd.date_range(start,end,freq="QS" if quarterly else "YS")
    for cut in cuts:
        nxt=cut+pd.DateOffset(months=3 if quarterly else 12)
        test=data[(data.decision_at>=cut)&(data.decision_at<nxt)]
        if test.empty: continue
        train=data[(data.mature_at<cut)&(data.date>="2006-01-01")]
        if rolling: train=train[train.date>=cut-pd.Timedelta(weeks=520)]
        assert train.mature_at.max()<test.decision_at.min()
        assert set(train.row_id).isdisjoint(test.row_id)
        model=estimator(family,parameter)
        with threadpool_limits(limits=2):
            model.fit(train[features],train.basis)
            pred=model.predict(test[features])
        keep=["row_id","date","decision_at","mature_at","location","period","horizon","forward","target","basis","s","split","days_to_delivery"]
        out=test[keep].copy()
        out["pred_basis"]=np.maximum(pred,-.99)
        out["pred_spot"]=out.forward*(1+out.pred_basis)
        out["fit_cut"]=cut
        out["max_train_maturity"]=train.mature_at.max()
        out["n_train"]=len(train)
        pieces.append(out)
    return pd.concat(pieces,ignore_index=True) if pieces else pd.DataFrame()

def scores(d):
    err=d.pred_spot-d.target
    q=(d.pred_spot>d.forward).astype(float)
    cost=q*d.forward+(1-q)*d.target
    return {"n":len(d),"mae_dollar":float(np.abs(err).mean()),
            "mae_basis":float(np.abs(d.pred_basis-d.basis).mean()),
            "rmse_dollar":float(np.sqrt(np.mean(err**2))),
            "cost":float(cost.mean()),"cvar90":cvar(cost),
            "regret":float((cost-np.minimum(d.forward,d.target)).mean()),
            "forward_fraction":float(q.mean())}

def pair_ci(period,a,b,block=3,reps=1000):
    """Mean(a-b) with delivery-month blocks; all origins move together."""
    z=pd.DataFrame({"period":np.asarray(period),"v":np.asarray(a)-np.asarray(b)})
    grouped=z.groupby("period").v.agg(["sum","count"]).sort_index()
    sums=grouped["sum"].to_numpy(); counts=grouped["count"].to_numpy()
    rng=np.random.default_rng(SEED+block)
    boots=[]
    for _ in range(reps):
        starts=rng.integers(0,len(sums),size=int(np.ceil(len(sums)/block)))
        idx=np.concatenate([(np.arange(s,s+block)%len(sums)) for s in starts])[:len(sums)]
        boots.append(sums[idx].sum()/counts[idx].sum())
    return float(sums.sum()/counts.sum()),float(np.quantile(boots,.025)),float(np.quantile(boots,.975))

def main():
    started=time.perf_counter()
    cfg=json.loads((ROOT/"data/processed/features.json").read_text(encoding="utf-8"))
    d=pd.read_parquet(ROOT/"data/processed/panel_lag5.parquet").sort_values(["decision_at","location"])
    tune=[];chosen={};preds=[]
    for h in [1,3]:
        dh=d[d.horizon==h]
        for family,grid in [("ridge",[.1,10,1000]),("hgb",[7,15])]:
            vals=[]
            for parameter in grid:
                # Same hyperparameter search budget for base and return-augmented models.
                errors=[]
                for variant in ["base","full"]:
                    p=predict_schedule(dh,cfg["5"][variant],family,parameter,"2016-01-01","2019-01-01",quarterly=False)
                    p=p[p.mature_at<"2020-01-01"]
                    error=float(np.abs(p.pred_basis-p.basis).mean())
                    tune.append({"horizon":h,"family":family,"parameter":parameter,"variant":variant,"validation_mae_basis":error})
                    errors.append(error)
                vals.append((np.mean(errors),parameter))
            parameter=min(vals)[1];chosen[f"{h}_{family}"]=parameter
            print("CHOSEN",h,family,parameter,flush=True)
            for variant in ["base","full"]:
                p=predict_schedule(dh,cfg["5"][variant],family,parameter,"2016-01-01","2026-10-01")
                p["family"]=family;p["variant"]=variant;p["tag"]="main"
                preds.append(p)
    pd.DataFrame(tune).to_csv(ROOT/"outputs/tables/tuning_v1.csv",index=False)
    save_json("outputs/tables/chosen_v1.json",chosen)
    pred=pd.concat(preds,ignore_index=True)
    pred.to_parquet(ROOT/"outputs/tables/predictions_v1.parquet",index=False)
    evaluate(pred,"main")
    # Prespecified robustness uses the same fitted hyperparameters, never retunes on test.
    robust=[]
    for tag,lag,base,full,rolling in [
        ("lag12",12,"base","full",False),("lag19",19,"base","full",False),
        ("rolling10y",5,"base","full",True),("no_hydrology",5,"no_hydro","no_hydro_full",False),
        ("matched_returns",5,"base","matched",False),("year_old_returns",5,"base","old",False)]:
        dr=pd.read_parquet(ROOT/f"data/processed/panel_lag{lag}.parquet").sort_values(["decision_at","location"])
        cc=cfg[str(lag)].copy()
        if full=="matched":
            mapped=np.where(dr.location.isin(["Cincinnati","Lower Ohio"]),"ohio","miss")
            extra=[]
            for suffix in ["log","change4","anomaly13","lag2","lag8"]:
                col="matched_"+suffix
                dr[col]=np.where(mapped=="ohio",dr["empty_ohio_up_empty_"+suffix],dr["empty_miss_up_empty_"+suffix])
                extra.append(col)
            cc["matched"]=cc["base"]+extra
        if full=="old":
            # shortcut: 52 valid quote rows approximate a year; use calendar as-of lags for exact annual effects.
            extra=[]
            for col in cc["return_features"]:
                old="old_"+col
                dr[old]=dr.groupby(["horizon","location"])[col].shift(52)
                extra.append(old)
            cc["old"]=cc["base"]+extra
        for h in [1,3]:
            for variant,fs in [("base",base),("full",full)]:
                p=predict_schedule(dr[dr.horizon==h],cc[fs],"hgb",chosen[f"{h}_hgb"],
                                   "2020-01-01","2026-10-01",rolling=rolling)
                p["family"]="hgb";p["variant"]=variant;p["tag"]=tag;robust.append(p)
        print("ROBUST",tag,flush=True)
    rob=pd.concat(robust,ignore_index=True)
    rob.to_parquet(ROOT/"outputs/tables/robust_predictions_v1.parquet",index=False)
    evaluate(rob,"robust")
    calibration_and_risk(pred)
    elapsed=time.perf_counter()-started
    save_json("outputs/tables/experiment_runtime_v1.json",{"seconds":elapsed,"seed":SEED,
              "test_predictions":int((pred.split=="test").sum()),"robust_predictions":len(rob)})
    print("EXPERIMENTS DONE",round(elapsed,1),"seconds",flush=True)

def evaluate(pred,label,version="v1"):
    test=pred[pred.split=="test"].copy()
    test["quote_year"]=test.date.dt.year
    test["q"]=(test.pred_spot>test.forward).astype(float)
    test["cost"]=test.q*test.forward+(1-test.q)*test.target
    rows=[]
    keys=["tag","horizon","family","variant"]
    for g,sub in test.groupby(keys):
        for region,ss in [("ALL",sub)]+list(sub.groupby("location")):
            rows.append(dict(zip(keys,g),market=region,**scores(ss)))
    pd.DataFrame(rows).to_csv(ROOT/f"outputs/tables/{label}_metrics_{version}.csv",index=False)
    years=[]
    for g,sub in test.groupby(keys+["quote_year","location"]):
        years.append(dict(zip(keys+["quote_year","location"],g),**scores(sub)))
    pd.DataFrame(years).to_csv(ROOT/f"outputs/tables/{label}_year_metrics_{version}.csv",index=False)
    comparisons=[]
    for g,sub in test.groupby(["tag","horizon","family"]):
        full=sub[sub.variant=="full"].set_index("row_id").sort_index()
        base=sub[sub.variant=="base"].set_index("row_id").sort_index()
        assert full.index.equals(base.index)
        for market in ["ALL","St. Louis"]:
            mask=np.ones(len(base),bool) if market=="ALL" else base.location.eq(market).to_numpy()
            for metric in ["mae_basis","cost"]:
                a=full.loc[mask];b=base.loc[mask]
                if metric=="mae_basis":
                    va=np.abs(a.pred_basis-a.basis);vb=np.abs(b.pred_basis-b.basis)
                else: va=a.cost;vb=b.cost
                for block in [3,6]:
                    mean,lo,hi=pair_ci(a.period,va,vb,block)
                    comparisons.append(dict(zip(["tag","horizon","family"],g),market=market,metric=metric,
                                            block_months=block,full_minus_base=mean,ci_low=lo,ci_high=hi,n=len(a)))
    pd.DataFrame(comparisons).to_csv(ROOT/f"outputs/tables/{label}_paired_{version}.csv",index=False)
    baseline=[]
    for h,sub in test.groupby("horizon"):
        for market in ["ALL","St. Louis"]:
            z=sub[sub.variant.eq("base")].drop_duplicates("row_id")
            if market!="ALL":z=z[z.location.eq(market)]
            # Select constant reserve on validation only; risk-neutral optimum is an endpoint.
            v=pred[(pred.horizon==h)&pred.split.eq("validation")].drop_duplicates("row_id")
            v=v[v.mature_at<"2020-01-01"]
            if market!="ALL":v=v[v.location.eq(market)]
            qv=float(v.forward.mean()<v.target.mean())
            for name,q in [("always_spot",0),("always_forward",1),("equal_split",.5),("validation_fixed",qv)]:
                c=q*z.forward+(1-q)*z.target
                baseline.append({"horizon":h,"market":market,"policy":name,"q":q,"n":len(z),
                                 "cost":float(c.mean()),"cvar90":cvar(c),"regret":float((c-np.minimum(z.forward,z.target)).mean())})
    pd.DataFrame(baseline).drop_duplicates().to_csv(ROOT/f"outputs/tables/{label}_fixed_policies_{version}.csv",index=False)

def calibration_and_risk(pred,version="v1"):
    riskrows=[];calrows=[];details=[]
    for (h,fam,variant,loc),z in pred.groupby(["horizon","family","variant","location"]):
        if fam!="hgb":continue
        z=z.sort_values("decision_at").copy()
        # Complete delivery-month clusters receive equal weight in residual scenarios.
        residuals=z.assign(error=z.basis-z.pred_basis,score=np.abs(z.basis-z.pred_basis))
        past=pd.DataFrame(columns=residuals.columns);q_adapt=None;seen=set()
        for _,row in z[z.split=="test"].iterrows():
            eligible=residuals[residuals.mature_at<row.decision_at].sort_values("decision_at")
            periods=sorted(eligible.period.unique())[-52:]
            eligible=eligible[eligible.period.isin(periods)]
            assert eligible.empty or eligible.mature_at.max()<row.decision_at
            if len(periods)<24:continue
            errors=eligible.error.to_numpy(dtype=float)
            abs_scores=eligible.score.to_numpy(dtype=float)
            if q_adapt is None:
                q_adapt=float(np.quantile(abs_scores,.9));seen=set(eligible.row_id)
            for _,rr in eligible.iterrows():
                if rr.row_id not in seen:
                    q_adapt=max(.001,q_adapt+.025*(float(rr.score>q_adapt)-.1))
                    seen.add(rr.row_id)
            widths={"rolling":float(np.quantile(abs_scores,.9)),"online_sgd":q_adapt}
            for name,width in widths.items():
                calrows.append({"horizon":h,"variant":variant,"location":loc,"period":row.period,
                                "method":name,"covered":float(abs(row.basis-row.pred_basis)<=width),"width_basis":2*width})
            scen=np.maximum(.01,row.forward*(1+row.pred_basis+errors))
            for lam in [0,.25,.5,1]:
                rho=(1-lam)*scen.mean()+lam*cvar(scen)
                for kr in [0,.05,.2]:
                    q=float(reserve(rho,row.forward,kr*row.forward))
                    for fee in [0,.25,.5]:
                        # Recompute decisions under the known scenario fee, not charge it after selection.
                        q=float(reserve(rho,row.forward+fee,kr*row.forward))
                        c=q*(row.forward+fee)+(1-q)*row.target+kr*row.forward*q*q/2
                        riskrows.append({"horizon":h,"variant":variant,"location":loc,"period":row.period,
                                         "date":row.date,"lambda":lam,"kappa_ratio":kr,"fee":fee,"q":q,
                                         "cost":c,"regret":c-min(row.forward+fee,row.target)})
    risk=pd.DataFrame(riskrows)
    risk.to_parquet(ROOT/f"outputs/tables/risk_decisions_{version}.parquet",index=False)
    summaries=[]
    for g,z in risk.groupby(["horizon","variant","location","lambda","kappa_ratio","fee"]):
        keys=["horizon","variant","location","lambda","kappa_ratio","fee"]
        summaries.append(dict(zip(keys,g),mean_cost=float(z.cost.mean()),cvar90=cvar(z.cost),
                              regret=float(z.regret.mean()),q_mean=float(z.q.mean()),n=len(z)))
    pd.DataFrame(summaries).to_csv(ROOT/f"outputs/tables/risk_metrics_{version}.csv",index=False)
    cal=pd.DataFrame(calrows)
    cal.groupby(["horizon","variant","location","method"]).agg(
        coverage=("covered","mean"),mean_width=("width_basis","mean"),n=("covered","size")).reset_index().to_csv(
        ROOT/f"outputs/tables/calibration_{version}.csv",index=False)
if __name__=="__main__":
    main()

