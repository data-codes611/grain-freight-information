"""Rebuild all eight tables and the fixed-policy risk figure for the AE manuscript."""
from common import ROOT, np, json
from pathlib import Path
import importlib
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

paper=importlib.import_module("22_paper_tables")
out=ROOT/"ae"
paper.out=out
for ext in ("tex","csv"):
    f=ROOT/"revision"/("coverage."+ext)
    (out/f.name).write_text(f.read_text().replace("$M_","$K_"))
t=pd.read_csv(out/"price_tests.csv").query("signal=='anomaly13' and release==5 and lag==3")
rows=[]
for label,key in [("Earlier","pre"),("Evaluation","test"),("Omit Oct 2022","dropOct")]:
    for r in t[t["sample"]==key].sort_values("h").itertuples():
        rows.append([label,r.h,r.n,r.alpha,r.beta,r.pcal if r.pcal>=.001 else "$<0.001$",r.ark,r.miss,r.ohio,100*r.partial,r.p])
paper.table("price","Forward price calibration and conditional associations with empty barge counts",
            ["Sample","$h$","$N$",r"$\hat\alpha$",r"$\hat\beta$","$p_F$","Ark","Miss","Ohio",r"$R^2_p$\\(\%)","$p_Z$"],
            "lrrrrrrrrrr",rows)
e=pd.read_csv(out/"effects.csv")
rows=[]
for mode,desc in [("linear","Linear"),("pooled","Primary"),("cost_basis","Ratio cost"),("fixed_spread","Dollar fixed"),("spread","Dollar cost")]:
    for r in e[e["mode"]==mode].sort_values(["family","h"]).itertuples():
        if mode=="cost_basis" and r.h==1:
            # This validation choice is identical to the primary rule at one month.
            a=e[(e["mode"]=="pooled")&(e.family==r.family)&(e.h==1)].iloc[0]
            np.testing.assert_allclose([r.delta,r.mae,r.mix,r.placement],[a.delta,a.mae,a.mix,a.placement])
            continue
        rows.append([{"hgb":"Boost","ridge":"Ridge","ols":"OLS"}[r.family],desc,r.h,r.mae,r.mae_3_lo,r.mae_3_hi,
                     r.mse,r.mix,r.placement,r.delta,r.xfull])
paper.table("loss","Changes in forecast loss and the cost of switching at a given frequency",
            ["Model","Fit","$h$",r"$\Delta$MAE","Lower","Upper",r"$\Delta$MSE","$M$","$T$",r"$\Delta$",r"$\bar X^1$"],
            "llrrrrrrrrr",rows)
assert len(rows)==16
for name in ["times.ttf","timesbd.ttf"]:
    font=Path("C:/Windows/Fonts")/name
    if font.exists():font_manager.fontManager.addfont(font)
font_manager.findfont("Times New Roman",fallback_to_default=False)
plt.rcParams.update({"font.family":"Times New Roman","pdf.fonttype":42,"font.size":12,
                     "xtick.color":"black","ytick.color":"black","axes.labelcolor":"black",
                     "axes.spines.top":False,"axes.spines.right":False,"axes.spines.left":False,
                     "axes.spines.bottom":False,"axes.titleweight":"bold","axes.titlepad":7})
palette=json.loads((ROOT/"data/visual/palette.json").read_text())["colors"]
x=pd.read_csv(out/"curves.csv").query("family=='ridge' and h==3")
fig,axes=plt.subplots(1,2,figsize=(10,3.8),sharex=True,sharey=True)
fig.subplots_adjust(wspace=.11,bottom=.22,top=.82,left=.09,right=.97)
for ax,mode,title in zip(axes,["pooled","cost_basis"],["A   Forecast error","B   Purchase cost"]):
    v=x[x["mode"]==mode]
    assert len(v)==101
    ax.set_title(title,loc="left")
    a=v.a.to_numpy()*1000
    base,full=v.base.to_numpy()*100,v.full.to_numpy()*100
    ax.set_xlim(-1,101)
    ax.set_ylim(-45,126)
    ax.set_xticks([0,20,40,60,80,100])
    ax.set_yticks([-40,0,40,80,120])
    ax.tick_params(length=0,pad=6)
    ax.grid(axis="y",lw=.6,color="#d9dce4")
    ax.axhline(0,color="black",lw=.9,ls=(0,(4,3)))
    ax.fill_between(a,base,full,color=palette[2],alpha=.13,zorder=1)
    ax.plot(a,base,lw=2.5,color=palette[4],label="Without counts")
    ax.plot(a,full,lw=2.5,color=palette[0],label="With counts")
    row=e[(e["mode"]==mode)&(e.family=="ridge")&(e.h==3)].iloc[0]
    for cut,color in [(row.basecut,palette[4]),(row.fullcut,palette[0])]:
        if cut>0:
            ax.scatter(cut*1000,0,s=55,facecolors=palette[9],edgecolors=color,lw=1.6,zorder=5)
            assert abs(np.interp(cut*1000,a,base if color==palette[4] else full))<.01
    assert np.all(full>base)
axes[0].set_ylabel("US cents per short ton",labelpad=8)
axes[1].legend(loc="upper left",frameon=True,edgecolor="white",framealpha=1,ncol=1,borderaxespad=0,handlelength=1.8)
fig.text(.53,.065,"Absolute risk aversion   ×   1000",ha="center",color="black")
fig.savefig(out/"24_risk_premiums.pdf",bbox_inches="tight",pad_inches=.07,metadata={"Author":"","CreationDate":None})
plt.close(fig)
print("Eight tables and risk curves checked.")
