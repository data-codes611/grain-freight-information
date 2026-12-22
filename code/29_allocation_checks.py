"""Re-estimate switching frequencies within every block draw and every month omission."""
from common import ROOT, SEED, np
import pandas as pd

out=ROOT/"ae"
all_rows=pd.concat([pd.read_parquet(ROOT/"revision/decisions.parquet"),pd.read_parquet(out/"linear.parquet")],ignore_index=True)
effects=pd.read_csv(out/"effects.csv").set_index(["mode","family","h"])
result=[]
for key,z in all_rows.groupby(["mode","family","horizon"]):
    y=z.forward-z.target
    group=[z.period,z.location,z.qbase,z.period.astype(str).str[-2:]]
    totals=pd.DataFrame(dict(n=np.ones(len(z)),d=z.change,y=y,dy=z.change*y)).groupby(group).sum()
    a=totals.unstack([1,2,3],fill_value=0)
    n=len(a)
    def recompute(weights):
        v,counts,changes,spreads=[weights@a[k].to_numpy() for k in ["dy","n","d","y"]]
        m=(changes*spreads/np.maximum(counts,1)).sum(axis=1)/counts.sum(axis=1)
        delta=v.sum(axis=1)/counts.sum(axis=1)
        return np.column_stack([delta,m,delta-m])
    obs=recompute(np.ones((1,n)))[0]
    np.testing.assert_allclose(obs,effects.loc[key,["delta","mix","placement"]].to_numpy(float),atol=1e-10)
    omitted=recompute(1.-np.eye(n))
    for b in [3,6]:
        start=np.random.default_rng(SEED+b).integers(0,n,(1000,(n+b-1)//b))
        ix=((start[:,:,None]+np.arange(b))%n).reshape(1000,-1)[:,:n]
        weights=np.zeros((1000,n))
        np.add.at(weights,(np.arange(1000)[:,None],ix),1)
        assert np.all(weights.sum(1)==n)
        lo,hi=np.quantile(recompute(weights),[.025,.975],axis=0)
        np.testing.assert_allclose([lo[0],hi[0]],effects.loc[key,[f"delta_{b}_lo",f"delta_{b}_hi"]].to_numpy(float),atol=1e-10)
        for j,label in enumerate(["delta","mix","placement"]):
            result.append([*key,b,label,obs[j],lo[j],hi[j],omitted[:,j].min(),omitted[:,j].max(),omitted[a.index.astype(str)=="2022-10",j].item()])
r=pd.DataFrame(result,columns=["mode","family","h","block","part","observed","lo","hi","omit_min","omit_max","dropOct"])
r.to_csv(out/"allocation.csv",index=False)
print(r.query("mode=='pooled' and family=='hgb' and part=='placement'").round(4).to_string(index=False))

