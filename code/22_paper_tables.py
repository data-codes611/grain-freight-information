"""Generate the six inline manuscript tables from archived observations and rebuilt decisions."""
from common import ROOT, np
import pandas as pd
out=ROOT/"revision"
src=ROOT/"outputs/tables"
s=pd.read_csv(out/"comparison.csv")
m=pd.read_csv(out/"settlement.csv")
q=pd.read_csv(out/"quote_audit.csv")
markets=["Twin Cities","Mid-Mississippi","Lower Illinois","St. Louis","Cincinnati","Cairo-Memphis"]
tariff=[6.19,5.32,4.64,3.99,4.69,3.14]
names={"hgb":"Boost","ridge":"Ridge"}
designs={"pooled":"Primary","transfer":"Omitted market","curve":"Price controls","cost_basis":"Ratio, cost tuned","fixed_spread":"Dollars, fixed","spread":"Dollars, cost tuned"}
def f(a):
    if isinstance(a,str): return a
    if isinstance(a,(int,np.integer)): return str(a)
    assert np.isfinite(a)
    return "$"+format(a,".3f").replace("-0.000","0.000")+"$"
def table(name,title,cols,align,rows):
    assert all(len(r)==len(align)==len(cols) for r in rows)
    lines=[r"\begin{table}[!htbp]\centering",r"\caption{"+title+r"}\label{tab:"+name+"}",
           r"\begingroup\small\setlength{\tabcolsep}{2.5pt}\renewcommand{\arraystretch}{1.14}",
           r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}"+align+r"@{}}\toprule",
           " & ".join(r"\shortstack{"+c+"}" for c in cols)+r" \\\midrule"]
    for row in rows:
        lines.append(" & ".join(map(f,row))+r" \\")
    lines.extend([r"\bottomrule\end{tabular*}\endgroup",r"\end{table}"])
    (out/(name+".tex")).write_text("\n".join(lines)+"\n")
    pd.DataFrame(rows,columns=cols).to_csv(out/(name+".csv"),index=False)

rows=[]
for loc,r in zip(markets,tariff):
    x=q[q.location==loc]
    a=x[x.horizon==1]; b=x[x.horizon==3]
    rows.append([loc,r,len(a),len(b),a.period.nunique(),b.period.nunique(),len(set(a.period)&set(b.period)),a.forward.median(),b.forward.median()])
table("coverage","Freight quotations and delivery months by origin",["Market","Tariff","$N_1$","$N_3$","$M_1$","$M_3$","Paired",r"Median\\$F_1$",r"Median\\$F_3$"],"lrrrrrrrr",rows)
main=s[(s["mode"]=="pooled") & s.region.isin(["St. Louis","ALL"])].sort_values(["region","h","model"],ascending=[False,True,True])
rows=[]; flips=[]
for t in main.itertuples():
    c=["Six markets" if t.region=="ALL" else t.region,t.h,names[t.model]]
    rows.append(c+[t.cbase,t.cfull,t.delta,t.delta_3_lo,t.delta_3_hi,t.vs_forward,t.vs_season])
    flips.append(c+[t.switches,t.wins,t.to_forward,t.to_spot,t.to_forward_cost,t.to_spot_cost,t.per_switch])
table("costs","Mean quoted costs and paired differences by market scope and horizon",
      ["Sample","$h$","Model","Base","Counts",r"$\Delta$","Lower","Upper",r"vs\\forward",r"vs\\season"],"lrlrrrrrrr",rows)
table("switch","Direction and cost of changing the purchase decision",
      ["Sample","$h$","Model","Changes","Wins",r"To\\book",r"To\\wait",r"Book\\effect",r"Wait\\effect",r"Per\\change"],"lrlrrrrrrr",flips)
rows=[]
for region in markets+["ALL"]:
    a=m[(m.region==region)&(m["mode"]=="pooled")].set_index("model")
    b=m[(m.region==region)&(m["mode"]=="transfer")].set_index("model")
    rows.append([region if region!="ALL" else "Six markets",int(a.n.iloc[0])]+[v for fam in names for v in (a.loc[fam,"one"],a.loc[fam,"three"],a.loc[fam,"gap"],b.loc[fam,"gap"])])
table("match","Matched cost changes and differences across horizons with and without local training records",
      ["Market","Pairs",r"Boost\\$D_1$",r"Boost\\$D_3$",r"Boost\\$G$",r"Boost\\$G_{-m}$",r"Ridge\\$D_1$",r"Ridge\\$D_3$",r"Ridge\\$G$",r"Ridge\\$G_{-m}$"],"lrrrrrrrrr",rows)
rows=[]
for fam in names:
    for mode in designs:
        z=m[(m["mode"]==mode)&(m.model==fam)&m.region.eq("ALL")].iloc[0]
        rows.append([names[fam],designs[mode],z.one,z.three,z.gap,z.gap_3_lo,z.gap_3_hi,z.gap_lo,z.gap_hi])
table("spec","Sensitivity of the matched horizon difference to the forecasting and pricing assumptions",
      ["Model","Specification","$D_1$","$D_3$","$G$",r"Block\\low",r"Block\\high",r"Price\\low",r"Price\\high"],"llrrrrrrr",rows)
rows=[]
for label,run,tag in [("Primary","main","six_markets"),("Delay of 12 days","robust","lag12"),("Delay of 19 days","robust","lag19"),("Rolling window","robust","rolling10y"),("No river gauges","robust","no_hydrology"),("One lock series","robust","matched_returns"),("Older counts","robust","year_old_returns"),("Midmonth","mid_month","six_markets"),("Without 2022","excluding_2022","six_markets"),("Only 2022","year_2022","six_markets"),("Seven markets","main","main")]:
    path=src/(run+"_paired_"+("v1" if tag=="main" else "v2")+".csv")
    v=pd.read_csv(path)
    t=v[(v.market=="ALL")&(v.metric=="cost")&(v.family=="hgb")&(v.block_months==3)&(v.tag==tag)].set_index("horizon")
    assert len(t)==2
    rows.append([label]+[n for h in (1,3) for n in [int(t.loc[h,"n"]),t.loc[h,"full_minus_base"],t.loc[h,"ci_low"],t.loc[h,"ci_high"]]])
table("checks","Paired changes in quoted cost for boosting under alternative information sets and samples",
      ["Comparison","$N_1$",r"$\Delta_1$","Lower","Upper","$N_3$",r"$\Delta_3$","Lower","Upper"],"lrrrrrrrr",rows)
