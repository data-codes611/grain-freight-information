"""Cross-check the added calculations with direct identities and alternate implementations."""
from common import ROOT, np
from scipy.special import logsumexp
from scipy.stats import chi2
import pandas as pd

out=ROOT/"ae"
prices=pd.read_csv(out/"price_tests.csv")
terms=pd.read_csv(out/"coefficients.csv")
panel=pd.read_parquet(ROOT/"data/processed/panel_lag5.parquet")
panel=panel[panel.location!="Lower Ohio"].copy()
panel["month"]=panel.delivery_start.dt.month
names=[f"empty_{k}_up_empty_anomaly13" for k in ["ark","miss","ohio"]]
def close(a,b):np.testing.assert_allclose(a,b,rtol=1e-8,atol=1e-8)
for h,s in panel.groupby("horizon"):
    d=s[s.split=="test"]
    x=pd.get_dummies(d[["location","month","forward","s","days_to_delivery"]],columns=["location","month"],drop_first=True,dtype=float)
    x.insert(0,"constant",1.)
    # Frisch-Waugh-Lovell regression with the full calendar covariance written as a matrix.
    residual=lambda y:y-x.to_numpy()@np.linalg.pinv(x.to_numpy())@y
    z=residual(d[names].to_numpy())
    y=residual((d.target-d.forward).to_numpy())
    coef=np.linalg.pinv(z)@y
    u=y-z@coef
    idx=(d.delivery_start.dt.year*12+d.delivery_start.dt.month).to_numpy()
    moments=pd.DataFrame(np.linalg.pinv(z).T*u[:,None]).groupby(idx).sum()
    for L in [3,6]:
        dist=np.abs(np.subtract.outer(moments.index.to_numpy(),moments.index.to_numpy()))
        cov=moments.to_numpy().T@np.maximum(0,1-dist/(L+1))@moments.to_numpy()
        r=prices.query("sample=='test' and h==@h and lag==@L and release==5 and signal=='anomaly13'").iloc[0]
        check=terms.query("sample=='test' and h==@h and lag==@L and release==5 and signal=='anomaly13' and reg=='spread'").set_index("term")
        close(coef,[r.ark,r.miss,r.ohio])
        close(np.sqrt(np.diag(cov)),check.loc[names,"se"])
        close(chi2.sf(coef@np.linalg.inv(cov)@coef,3),r.p)
        close(1-u@u/(y@y),r.partial)
f=pd.read_parquet(out/"linear.parquet")
assert f.row_id.is_unique and (f.last_label<f.fit_cut).all()
pred=pd.concat([pd.read_parquet(ROOT/"revision/decisions.parquet"),f],ignore_index=True)
effects=pd.read_csv(out/"effects.csv").set_index(["mode","family","h"])
risks=pd.read_csv(out/"risk.csv")
curves=pd.read_csv(out/"curves.csv")
assert (len(effects),len(prices),len(risks),len(curves))==(26,72,260,2626)
for key,z in pred.groupby(["mode","family","horizon"]):
    r=effects.loc[key]
    fwd=z.forward.to_numpy()
    premium=z.target.to_numpy()-fwd
    a=(z.base.to_numpy()<=fwd)*premium
    b=(z.full.to_numpy()<=fwd)*premium
    close([a.mean(),b.mean(),(b-a).mean()],[r.xbase,r.xfull,r.delta])
    close([np.mean(abs(z.full-z.target)-abs(z.base-z.target)),np.mean((z.full-z.base)*(z.full+z.base-2*z.target))],[r.mae,r.mse])
    split=z.groupby(["location","qbase",z.period.astype(str).str[-2:]])
    # Sum the spread over eligible dates times the share assigned to switch.
    val=sum((c.qfull-c.qbase).sum()*(c.forward-c.target).mean() for _,c in split)/len(z)
    close(val,r.mix)
    close((b-a).mean()-val,r.placement)
    m,fam,h=key
    for sample,valid in [("test",np.ones(len(a),bool)),("dropOct",(z.period.astype(str)!="2022-10").to_numpy())]:
        rows=risks.query("mode==@m and family==@fam and h==@h and sample==@sample")
        assert len(rows)==5
        for q in rows.itertuples():
            def equiv(v):
                x=v[valid]
                return (logsumexp(q.a*x)-np.log(len(x)))/q.a if q.a else x.mean()
            close([equiv(a),equiv(b),equiv(b)-equiv(a)],[q.base,q.full,q.diff])
            if sample=="test":
                row=curves.query("mode==@m and family==@fam and h==@h and a==@q.a").iloc[0]
                close([row.base,row.full],[q.base,q.full])
    for v,k in [(a,r.basecut),(b,r.fullcut)]:
        if k>0:close(np.mean(np.exp(k*v)),1)
        else:assert v.mean()>=0
print("Verified primary coefficient and covariance calculations, 26 rule pairs, 260 risk comparisons and break-even points.")

