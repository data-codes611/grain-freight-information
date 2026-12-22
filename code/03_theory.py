"""Finite checks for explicit propositions and a conserved two-terminal fleet DP."""
from common import *
from functools import lru_cache
from itertools import product
import pandas as pd
import time

def fleet_case(capacity, arrivals, fleet, initial_up, loaded_lag, empty_lag, policy="optimal", terminal=10.0):
    H = len(capacity)
    assert len(arrivals)==H and fleet >= initial_up >= 0 and min(capacity)>=0 and min(arrivals)>=0
    visited = 0
    @lru_cache(None)
    def solve(t,e,d,lp,rp,b):
        nonlocal visited
        visited += 1
        assert e+d+sum(lp)+sum(rp)==fleet
        if t==H:
            return terminal*b, ()
        e += rp[0]; d += lp[0]; b += arrivals[t]
        choices=[]
        xmax=min(e,b,capacity[t])
        xs=range(xmax+1) if policy=="optimal" else [xmax]
        for x in xs:
            vmax=min(d,capacity[t]-x)
            vs=range(vmax+1) if policy=="optimal" else [vmax if policy=="grain_first" else 0]
            for v in vs:
                future,path=solve(t+1,e-x,d-v,lp[1:]+(x,),rp[1:]+(v,),b-x)
                value=(b-x)+future
                choices.append((value,((x,v,b-x),)+path))
        return min(choices,key=lambda a:(a[0],a[1]))
    value,path=solve(0,initial_up,fleet-initial_up,(0,)*loaded_lag,(0,)*empty_lag,0)
    return value,path,visited

def brute_toy(capacity,arrivals,fleet,initial_up,loaded_lag,empty_lag):
    # Independent exhaustive action-string check, intentionally limited to a tiny toy.
    H=len(capacity); best=float("inf")
    pairs=list(product(range(max(capacity)+1), repeat=2))
    for actions in product(pairs,repeat=H):
        e=initial_up; d=fleet-e; lp=[0]*loaded_lag; rp=[0]*empty_lag;b=0;cost=0;ok=True
        for t,(x,v) in enumerate(actions):
            e+=rp.pop(0);d+=lp.pop(0);b+=arrivals[t]
            if x>e or x>b or v>d or x+v>capacity[t]:
                ok=False;break
            e-=x;d-=v;b-=x;lp.append(x);rp.append(v);cost+=b
            assert e+d+sum(lp)+sum(rp)==fleet
        if ok: best=min(best,cost+10*b)
    return best

def main():
    rng=np.random.default_rng(SEED)
    checks={}
    max_gap=0.0
    for _ in range(400):
        s=rng.lognormal(2,0.7,53);f=float(rng.uniform(3,20))
        lam=float(rng.uniform());rho=(1-lam)*s.mean()+lam*cvar(s)
        k=float(rng.uniform(.1,5));q=float(reserve(rho,f,k))
        grid=np.linspace(0,1,2001)
        objective=grid*f+(1-grid)*rho+k*grid*grid/2
        best=objective.min()
        analytic=q*f+(1-q)*rho+k*q*q/2
        assert analytic <= best+1e-10
        q2=float(rng.uniform())
        identity=cvar(q2*f+(1-q2)*s)-(q2*f+(1-q2)*cvar(s))
        max_gap=max(max_gap,abs(identity))
        assert abs(identity)<1e-9
    checks["closed_form_and_cvar_cases"]=400
    checks["max_cvar_translation_homogeneity_error"]=max_gap
    for _ in range(1000):
        w0,w1,penalty,fee=rng.uniform(0,10,4);b=int(rng.integers(2,20))
        grain=(w0+w1+penalty)*(b-1)
        empty=w0*b+(w1+penalty)*(b-2)+fee
        assert abs((grain-empty)-(w1+penalty-w0-fee))<1e-10
    checks["priority_reversal_threshold_cases"]=1000
    vals=[]
    for _ in range(1000):
        probs=rng.dirichlet(np.ones(5));mus=rng.uniform(1,20,5);f=float(rng.uniform(1,20))
        coarse=min(f,float(probs@mus));refined=float(probs@np.minimum(f,mus))
        assert coarse-refined>=-1e-10
        vals.append(coarse-refined)
    checks["information_option_cases"]=1000
    checks["information_value_nonnegative"]=True
    # Same observed arrivals 2, different latent stocks: aggregate crossings cannot identify inventory.
    checks["nonidentification_witness"]={"observed_return":2,"history_A":{"previous_empty":1,"loads":1,"next_empty":2},
                                       "history_B":{"previous_empty":8,"loads":0,"next_empty":10}}
    checks["endogenous_forward_counterexample"]={
        "description":"rho(S)=12-e, F=10-2e, kappa=5, e in [0,1]; more empty state lowers both prices but q rises.",
        "q_at_e0":float(reserve(12,10,5)),"q_at_e1":float(reserve(11,8,5))}
    toy=([1,1,1],[1,1,1],2,1,1,1)
    dp=fleet_case(*toy)[0];brute=brute_toy(*toy)
    assert dp==brute
    checks["independent_toy_bruteforce"]={"dp":dp,"enumerated":brute}
    rows=[];witness=None
    caps=[(1,1,1,1,1,1),(2,2,2,2,2,2),(2,0,2,0,2,0),(1,2,0,1,2,0),(2,1,1,0,2,1)]
    demands=[(2,0,0,2,0,0),(0,0,3,0,0,3),(1,1,1,1,1,1),(0,2,0,2,0,2)]
    for fleet,up,L,R,c,a in product([2,4],[0,1,2],[1,2],[1,2,3],caps,demands):
        if up>fleet: continue
        opt,path,n=fleet_case(c,a,fleet,up,L,R)
        greedy,gp,_=fleet_case(c,a,fleet,up,L,R,"grain_first")
        no,_,_=fleet_case(c,a,fleet,up,L,R,"no_return")
        assert opt<=greedy+1e-9 and greedy<=no+1e-9
        row={"fleet":fleet,"initial_up":up,"loaded_lag":L,"empty_lag":R,
             "capacity":str(c),"arrivals":str(a),"optimal":opt,"grain_first":greedy,"no_return":no,"states":n}
        rows.append(row)
        if greedy>opt and witness is None:
            witness=dict(row,optimal_path=path,grain_first_path=gp)
    pd.DataFrame(rows).to_csv(ROOT/"outputs/tables/fleet_dp_grid.csv",index=False)
    grid=pd.DataFrame(rows)
    grid.assign(gap=grid.grain_first-grid.optimal).groupby("capacity").agg(
        cases=("gap","size"),mean_gap=("gap","mean"),worst_gap=("gap","max"),
        positive_cases=("gap",lambda x:int((x>0).sum()))).reset_index().to_csv(
        ROOT/"outputs/tables/fleet_regime_summary.csv",index=False)
    scaling=[]
    for B,H,R in product([2,4,6,8],[6,8,10],[1,2,3]):
        c=tuple([1,2,0][t%3] for t in range(H))
        a=tuple(2 if t%3==0 else 0 for t in range(H))
        start=time.perf_counter();val,path,n=fleet_case(c,a,B,B//2,1,R)
        greedy,_,_=fleet_case(c,a,B,B//2,1,R,"grain_first")
        assert val<=greedy+1e-9
        scaling.append(dict(fleet=B,horizon=H,empty_lag=R,states=n,seconds=time.perf_counter()-start,
                            optimal=val,grain_first=greedy))
    pd.DataFrame(scaling).to_csv(ROOT/"outputs/tables/fleet_scaling.csv",index=False)
    checks["fleet_cases"]=len(rows)
    checks["scaling_cases"]=len(scaling)
    checks["max_scaling_states"]=max(x["states"] for x in scaling)
    checks["grain_first_suboptimal_cases"]=sum(r["grain_first"]>r["optimal"] for r in rows)
    checks["grain_first_witness"]=witness
    checks["standard_result_warning"]="These propositions are structural checks, not claims of new mathematics."
    save_json("outputs/tables/theory_checks.json",checks)
    print("THEORY",len(rows),"fleet cases; grain-first suboptimal",checks["grain_first_suboptimal_cases"],flush=True)
if __name__=="__main__":
    main()

