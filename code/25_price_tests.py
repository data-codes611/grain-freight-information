"""Calibration and partial associations. All standard errors use monthly score vectors."""
from common import ROOT, np
import pandas as pd
from scipy.stats import chi2

out = ROOT/"ae"
out.mkdir(exist_ok=True)
rows = []
terms = []
forecasts = []

def fit(x, y, periods, lag):
    names = list(x)
    a = x.to_numpy(float)
    coef, _, rank, _ = np.linalg.lstsq(a, y, rcond=None)
    assert rank == a.shape[1]
    err = y - a @ coef
    months = pd.PeriodIndex(periods, freq="M")
    score = pd.DataFrame(a*err[:,None]).groupby(months).sum().reindex(
        pd.period_range(months.min(),months.max(),freq="M"),fill_value=0).to_numpy()
    # Bartlett window on the full calendar, including zero scores at missing dates.
    meat = score.T @ score
    for k in range(1,lag+1):
        cross = score[k:].T @ score[:-k]
        meat += (1-k/(lag+1))*(cross+cross.T)
    bread = np.linalg.inv(a.T @ a)
    cov = bread @ meat @ bread
    assert np.min(np.linalg.eigvalsh(cov)) > -1e-8
    np.testing.assert_allclose(a.T @ err,0,atol=1e-5)
    return pd.Series(coef,index=names),pd.DataFrame(cov,index=names,columns=names),1-err.var()/y.var()

def wald(b,v,keys,target):
    diff = b[keys].to_numpy()-target
    stat = diff @ np.linalg.solve(v.loc[keys,keys].to_numpy(),diff)
    return stat,chi2.sf(stat,len(keys))

for release in [5,12,19]:
    d = pd.read_parquet(ROOT/f"data/processed/panel_lag{release}.parquet")
    d = d[d.location!="Lower Ohio"].copy()
    d["month"] = d.delivery_start.dt.month
    d["constant"] = 1.
    assert d.row_id.is_unique
    for h,sub in d.groupby("horizon"):
        if release==5:
            names=[f"empty_{k}_up_empty_anomaly13" for k in ["ark","miss","ohio"]]
            ctl=pd.get_dummies(sub[["location","month"]].astype(str),drop_first=True,dtype=float)
            X=pd.concat([sub[["constant","forward","s","days_to_delivery"]],ctl,sub[names]],axis=1)
            assert not X.isna().any().any()
            test=sub[sub.split=="test"]
            for cut,te in test.groupby(test.decision_at.dt.to_period("Q").dt.start_time):
                tr=sub[sub.mature_at<cut]
                assert tr.mature_at.max()<cut<=te.decision_at.min()
                y=(tr.target-tr.forward).to_numpy()
                z=te[["row_id","location","period","horizon","target","forward"]].copy()
                z["fit_cut"],z["last_label"]=cut,tr.mature_at.max()
                for label,xs in [("base",X.drop(columns=names)),("full",X)]:
                    b,_,rank,_=np.linalg.lstsq(xs.loc[tr.index],y,rcond=None)
                    assert rank==xs.shape[1]
                    z[label]=te.forward+xs.loc[te.index]@b
                    z["q"+label]=(z[label]>z.forward).astype(int)
                    z["c"+label]=np.where(z["q"+label],z.forward,z.target)
                    z["mae"+label]=(z[label]-z.target).abs()
                forecasts.append(z)
        for period,mask in {"pre":sub.split!="test","test":sub.split=="test",
                            "dropOct":(sub.split=="test")&(sub.period.astype(str)!="2022-10")}.items():
            z=sub[mask].copy()
            if period=="test":assert len(z)=={1:1690,3:1718}[h]
            for signal in ["anomaly13","log"]:
                names=[f"empty_{k}_up_empty_{signal}" for k in ["ark","miss","ohio"]]
                keep=["constant","forward","s","days_to_delivery"]
                x=z.dropna(subset=names+keep).copy()
                assert (x.empty_available_at<=x.decision_at).all()
                controls=pd.get_dummies(x[["location","month"]].astype(str),drop_first=True,dtype=float)
                design=pd.concat([x[keep],controls,x[names]],axis=1)
                spot=x.target.to_numpy()
                spread=spot-x.forward.to_numpy()
                for lag in [3,6]:
                    key=dict(release=release,h=h,sample=period,signal=signal,lag=lag)
                    b0,v0,r0=fit(x[["constant","forward"]],spot,x.period,lag)
                    b,v,r=fit(design,spread,x.period,lag)
                    _,_,rc=fit(design.drop(columns=names),spread,x.period,lag)
                    w0,p0=wald(b0,v0,["constant","forward"],[0,1])
                    w,p=wald(b,v,names,0.)
                    rows.append(dict(**key,n=len(x),lost=len(z)-len(x),months=x.period.nunique(),
                        alpha=b0.constant,beta=b0.forward,alpha_se=np.sqrt(v0.iloc[0,0]),beta_se=np.sqrt(v0.iloc[1,1]),
                        wcal=w0,pcal=p0,cal_r2=r0,r2_controls=rc,r2=r,partial=(r-rc)/(1-rc),w=w,p=p,
                        ark=b[names[0]],miss=b[names[1]],ohio=b[names[2]]))
                    for label,co,vc in [("calibration",b0,v0),("spread",b,v)]:
                        for t in co.index:terms.append(dict(**key,reg=label,term=t,coef=co[t],se=np.sqrt(vc.loc[t,t])))
result=pd.DataFrame(rows)
f=pd.concat(forecasts,ignore_index=True)
assert len(f)==3408 and f.row_id.is_unique
f["mode"],f["family"]="linear","ols"
f["change"],f["delta"]=f.qfull-f.qbase,f.cfull-f.cbase
f.to_parquet(out/"linear.parquet",index=False)
result.to_csv(out/"price_tests.csv",index=False)
pd.DataFrame(terms).to_csv(out/"coefficients.csv",index=False)
print(result.query("release==5 and lag==3 and signal=='anomaly13'")[["h","sample","n","lost","alpha","beta","pcal","partial","ark","miss","ohio","w","p"]].round(4).to_string(index=False))
