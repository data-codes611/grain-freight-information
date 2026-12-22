"""Vector figures from the common-delivery evaluation. Requires Times New Roman."""
from common import ROOT, np, json
import os
from pathlib import Path
os.environ.setdefault("MPLCONFIGDIR",str(ROOT/"work/mplconfig"))
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
for name in ("times.ttf","timesbd.ttf"):
    f=Path("C:/Windows/Fonts")/name
    if f.exists(): font_manager.fontManager.addfont(f)
font_manager.findfont("Times New Roman",fallback_to_default=False)
plt.rcParams.update({"font.family":"Times New Roman","font.size":11,"pdf.fonttype":42,
                     "axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":.6,
                     "axes.labelcolor":"black","text.color":"black","axes.titleweight":"bold"})
C=json.loads((ROOT/"data/visual/palette.json").read_text())["colors"]
out=ROOT/"revision"
figdir=out/"figures"
figdir.mkdir(exist_ok=True)
def save(fig,name):
    fig.savefig(figdir/(name+".pdf"),bbox_inches="tight",pad_inches=.07,metadata={"Author":"","CreationDate":None})
    plt.close(fig)

z=pd.read_csv(out/"matched_cells.csv")
dates=pd.period_range("2020-01","2026-12",freq="M")
fig,axes=plt.subplots(2,2,figsize=(10.6,6.25),sharex=True,sharey=True)
fig.subplots_adjust(hspace=.34,wspace=.10,bottom=.15)
rows=[]
for ax,(name,family,field) in zip(axes.flat,[("A   Boosting   1 month","hgb","one"),("B   Boosting   3 months","hgb","three"),
                                          ("C   Ridge   1 month","ridge","one"),("D   Ridge   3 months","ridge","three")]):
    x=z[z.model==family]
    v=x.groupby("period")[field].sum()/len(x)
    assert len(v)==80 and abs(v.sum()-x[field].mean())<1e-9
    ax.set_title(name,loc="left",fontsize=12,pad=7)
    for t in dates:
        a,b=t.month-1,t.year-2020
        val=v.get(str(t),np.nan)
        rows.append([family,field,str(t),val])
        bg="#e4e6ed" if np.isfinite(val) else "white"
        ax.add_patch(Rectangle((a-.493,b-.485),.985,.97,fc=bg,ec="white",lw=.55))
        if np.isfinite(val) and val!=0:
            size=215*np.sqrt(abs(val)/.24)
            ax.scatter(a,b,s=size,color=C[0] if val>0 else C[4],edgecolors="white",linewidth=.35,zorder=3)
    ax.set(xlim=(-.55,11.55),ylim=(6.55,-.55),xticks=range(12),yticks=range(7))
    ax.set_xticklabels(list("JFMAMJJASOND"))
    ax.set_yticklabels(range(2020,2027))
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,labelbottom=True,labelsize=10)
handles=[Line2D([],[],marker="o",ls="",mfc=c,mec="none",ms=10,label=label) for c,label in [(C[4],"Lower cost"),(C[0],"Higher cost")]]
fig.legend(handles=handles,loc="lower center",frameon=False,ncol=2,bbox_to_anchor=(.51,.015),fontsize=11)
pd.DataFrame(rows,columns=["model","horizon","month","contribution_usd"]).to_csv(out/"monthly_contributions.csv",index=False)
save(fig,"22_monthly_contributions")

s=pd.read_csv(out/"settlement.csv")
order=["Twin Cities","Mid-Mississippi","Lower Illinois","St. Louis","Cincinnati","Cairo-Memphis","ALL"]
labels=["Twin Cities","Mid Mississippi","Lower Illinois","Saint Louis","Cincinnati","Cairo Memphis","All markets"]
fig,axes=plt.subplots(1,2,figsize=(10.4,4.5),sharey=True)
fig.subplots_adjust(bottom=.27,wspace=.09,left=.16)
for ax,f,head in zip(axes,["hgb","ridge"],["A   Boosting","B   Ridge"]):
    m=s[(s["mode"]=="pooled")&(s.model==f)].set_index("region").loc[order]
    ax.axvline(0,c="black",lw=.85,zorder=0)
    ax.axhspan(5.52,6.47,color="#eef1f6",zorder=-1)
    for i,r in enumerate(m.itertuples()):
        assert r.gap_lo<=r.gap<=r.gap_hi
        ax.plot([r.gap_lo,r.gap_hi],[i,i],c=C[3] if i<6 else C[0],lw=6,solid_capstyle="round")
        ax.scatter(r.gap,i,s=58,marker="D",c=C[9],edgecolors="black",linewidth=.75,zorder=4)
    ax.set(xlim=(-1.05,1.45),ylim=(6.6,-.6),xticks=[-1,0,1],yticks=np.arange(7))
    ax.set_yticklabels(labels)
    ax.set_title(head,loc="left",fontsize=12,pad=5)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y",length=0)
    ax.tick_params(axis="x",length=3)
fig.text(.56,.155,"Three months minus one month in USD per short ton",ha="center")
fig.legend(handles=[Line2D([],[],c=C[3],lw=5,label="Weekly price range"),Line2D([],[],ls="",marker="D",mfc=C[9],mec="black",label="Monthly mean")],loc="lower center",bbox_to_anchor=(.56,.01),frameon=False,ncol=2)
save(fig,"23_delivery_ranges")
