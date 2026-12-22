"""Sixteen evidence figures with a sampled palette and audited Times New Roman text."""
from common import *
os.environ["MPLCONFIGDIR"]=str(ROOT/"work/mplconfig")
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager, patheffects
from matplotlib.text import Text
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm, PowerNorm, LogNorm, to_rgb
from matplotlib.ticker import FuncFormatter, MaxNLocator
from matplotlib.path import Path as MplPath
from matplotlib.patches import PathPatch, Rectangle, Patch
from matplotlib.lines import Line2D
from matplotlib.backends.backend_pdf import PdfPages
from scipy.stats import gaussian_kde
from scipy.spatial import ConvexHull
from PIL import Image, ImageOps, ImageDraw, ImageFont
import seaborn as sns

FIGDIR=ROOT/"outputs/figures"
SOURCEDIR=FIGDIR/"source_data"
SOURCEDIR.mkdir(exist_ok=True)
for filename in ["times.ttf","timesbd.ttf","timesi.ttf","timesbi.ttf"]:
    path=Path("C:/Windows/Fonts")/filename
    if path.exists():font_manager.fontManager.addfont(str(path))
FONT=font_manager.findfont("Times New Roman",fallback_to_default=False)
C=json.loads((ROOT/"data/visual/palette.json").read_text(encoding="utf-8"))["colors"]
CMAP=LinearSegmentedColormap.from_list("reference_swatches",C,256)
DIV=LinearSegmentedColormap.from_list("signed_change",[C[0],C[2],"white",C[4],C[7]],256)
plt.rcParams.update({"font.family":"Times New Roman","font.size":11,"axes.labelsize":11,
    "xtick.labelsize":10,"ytick.labelsize":10,"legend.fontsize":10,
    "text.color":"black","axes.labelcolor":"black","axes.titlecolor":"black",
    "xtick.color":"black","ytick.color":"black","axes.edgecolor":"black",
    "axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":.6,
    "pdf.fonttype":42,"ps.fonttype":42,"svg.fonttype":"none",
    "figure.facecolor":"white","savefig.facecolor":"white","savefig.pad_inches":.12})
INTEGER=FuncFormatter(lambda value,pos: str(int(round(value))))
FIGS=[]

def numeric(ax):
    ax.xaxis.set_major_formatter(INTEGER);ax.yaxis.set_major_formatter(INTEGER)
    ax.tick_params(length=3,width=.6)

def panel(ax,label):
    ax.text(.02,.98,label,transform=ax.transAxes,ha="left",va="top",fontweight="bold",fontsize=12,
            bbox={"facecolor":"white","edgecolor":"none","alpha":.88,"pad":3},zorder=30)

def colorbar(fig,mappable,axes,label,ticks=None,**kwargs):
    options={"fraction":.035,"pad":.025};options.update(kwargs)
    cb=fig.colorbar(mappable,ax=axes,**options);cb.set_label(label)
    if ticks is not None:cb.set_ticks(ticks)
    else:cb.locator=MaxNLocator(nbins=5,integer=True)
    cb.formatter=INTEGER;cb.update_ticks();cb.minorticks_off();cb.outline.set_linewidth(.5)
    return cb

def source(name,data):
    data.to_csv(SOURCEDIR/(name+".csv"),index=False)

def save(fig,name,kind,caption,sources):
    fig.canvas.draw();texts=[]
    for item in fig.findobj(Text):
        value=item.get_text()
        if not value.strip() or not item.get_visible():continue
        assert "." not in value and "|" not in value,(name,value)
        rgb=to_rgb(item.get_color())
        assert np.allclose(rgb,(0,0,0)) or np.allclose(rgb,(1,1,1)),(name,value,item.get_color())
        actual=font_manager.findfont(item.get_fontproperties(),fallback_to_default=False)
        assert "times" in Path(actual).name.lower(),(name,value,actual)
        texts.append(value)
    for extension in ["pdf","svg","png"]:
        fig.savefig(FIGDIR/f"{name}.{extension}",dpi=300,bbox_inches="tight")
    FIGS.append({"figure":fig,"name":name,"type":kind,"caption":caption,"sources":sources,
                 "texts":texts,"sha256":sha256(FIGDIR/f"{name}.pdf")})
    print("FIGURE",name,kind,flush=True)

def ribbon(ax,x0,x1,y0,y1,width,color,alpha=.6,zorder=1):
    mid=(x0+x1)/2
    verts=[(x0,y0),(mid,y0),(mid,y1),(x1,y1),(x1,y1+width),
           (mid,y1+width),(mid,y0+width),(x0,y0+width),(x0,y0)]
    codes=[MplPath.MOVETO,MplPath.CURVE4,MplPath.CURVE4,MplPath.CURVE4,MplPath.LINETO,
           MplPath.CURVE4,MplPath.CURVE4,MplPath.CURVE4,MplPath.CLOSEPOLY]
    ax.add_patch(PathPatch(MplPath(verts,codes),facecolor=color,edgecolor="white",lw=.25,alpha=alpha,zorder=zorder))

def river_map():
    fig,ax=plt.subplots(figsize=(7.8,8.7),layout="constrained")
    countries=json.loads((ROOT/"data/visual/ne_50m_admin_0_countries_study_extent.geojson").read_text())
    for feature in countries["features"]:
        g=feature["geometry"];polygons=g["coordinates"] if g["type"]=="MultiPolygon" else [g["coordinates"]]
        for polygon in polygons:
            xy=np.array(polygon[0]);ax.fill(xy[:,0],xy[:,1],color="#f3f7ed",ec="white",lw=.8,zorder=0)
    borders=json.loads((ROOT/"data/visual/ne_50m_admin_1_states_provinces_lines_study_extent.geojson").read_text())
    for feature in borders["features"]:
        g=feature["geometry"];lines=g["coordinates"] if g["type"]=="MultiLineString" else [g["coordinates"]]
        for line in lines:
            xy=np.array(line);ax.plot(xy[:,0],xy[:,1],color="white",lw=.9,zorder=1)
    rivers=json.loads((ROOT/"data/visual/ne_10m_rivers_lake_centerlines_study_extent.geojson").read_text())
    major={"Mississippi":(C[0],3.2),"Ohio":(C[4],2.6),"Arkansas":(C[6],2.3),
           "Missouri":(C[2],2.2),"Illinois":(C[3],1.9),"Tennessee":(C[8],2.1)}
    for feature in sorted(rivers["features"],key=lambda f:f["properties"].get("name","") in major):
        name=feature["properties"].get("name","");color,width=major.get(name,(C[3],.65))
        g=feature["geometry"];lines=g["coordinates"] if g["type"]=="MultiLineString" else [g["coordinates"]]
        for line in lines:
            xy=np.array(line);ax.plot(xy[:,0],xy[:,1],color=color,lw=width,alpha=1 if name in major else .32,solid_capstyle="round",zorder=3)
    for text,x,y,rotation in [("Missouri",-95.6,42.3,-21),("Mississippi",-92.8,45.2,-46),
                              ("Illinois",-88.8,41.5,56),("Ohio",-84.5,39.2,14),
                              ("Arkansas",-95.7,35.7,-22),("Tennessee",-85.8,34.5,-8)]:
        ax.text(x,y,text,rotation=rotation,fontsize=13,color="black",zorder=5,
                path_effects=[patheffects.withStroke(linewidth=3,foreground="white")])
    usgs=json.loads((ROOT/"data/raw/usgs_daily.json").read_text())
    sites={s["sourceInfo"]["siteCode"][0]["value"]:s["sourceInfo"] for s in usgs["value"]["timeSeries"]}
    records=[]
    for code,label,offset in [("07010000","Saint Louis",(14,8)),("07032000","Memphis",(14,-7))]:
        info=sites[code];coord=info["geoLocation"]["geogLocation"];x=coord["longitude"];y=coord["latitude"]
        ax.scatter(x,y,s=62,c="black",ec="white",lw=1.3,zorder=8)
        ax.annotate(label,(x,y),xytext=offset,textcoords="offset points",fontsize=13,color="black",zorder=9,
                    path_effects=[patheffects.withStroke(linewidth=3,foreground="white")])
        records.append({"site":code,"label":label,"longitude":x,"latitude":y})
    ax.set(xlim=(-97.6,-80),ylim=(28.1,48.5));ax.set_aspect(1/np.cos(np.deg2rad(38)))
    ax.set_xticks([-96,-92,-88,-84,-80],["96 W","92 W","88 W","84 W","80 W"])
    ax.set_yticks([30,35,40,45],["30 N","35 N","40 N","45 N"])
    for spine in ax.spines.values():spine.set_visible(False)
    ax.tick_params(length=0,pad=5)
    source("01_gauge_locations",pd.DataFrame(records))
    save(fig,"01_river_system","geographic_map",
         "河网与水文观测位置。Natural Earth 静态概化河流及边界仅作地理背景，黑点为本研究 USGS 原始文件所载水文站；不表示船舶轨迹、实测航线或企业库存。六条主河流使用色卡中的不同色阶。",
         ["data/visual/*study_extent.geojson","data/raw/usgs_daily.json"])

def directional_ribbons(flow):
    branches=[("miss","Mississippi"),("ohio","Ohio"),("ark","Arkansas")]
    categories=[("up_empty","Up empty"),("up_loaded","Up loaded"),("down_empty","Down empty"),
                ("down_grain_loaded","Down grain"),("down_non-grain_loaded","Down other")]
    columns=[f"{b}_{s}" for b,_ in branches for s,_ in categories]
    z=flow.loc[flow.index>="2020-01-01",columns].dropna()
    assert len(z)>250 and z.ge(0).all().all()
    values=np.array([[z[f"{b}_{s}"].mean() for s,_ in categories] for b,_ in branches])
    normalized=values/values.sum()*.80
    left=normalized.sum(axis=1);right=normalized.sum(axis=0)
    ly=np.cumsum(np.r_[.06,left[:-1]+.06]);ry=np.cumsum(np.r_[.04,right[:-1]+.04])
    fig,ax=plt.subplots(figsize=(11.5,6.8),layout="constrained")
    left_cursor=ly.copy();right_cursor=ry.copy()
    for i in range(3):
        for j in range(5):
            width=normalized[i,j]
            ribbon(ax,.23,.77,left_cursor[i],right_cursor[j],width,C[[0,3,5][i]],.65)
            left_cursor[i]+=width;right_cursor[j]+=width
    for i,(_,label) in enumerate(branches):
        ax.add_patch(Rectangle((.212,ly[i]),.018,left[i],fc=C[[0,3,5][i]],ec="none"))
        ax.text(.195,ly[i]+left[i]/2,label,ha="right",va="center",fontsize=13)
    for j,(_,label) in enumerate(categories):
        ax.add_patch(Rectangle((.77,ry[j]),.018,right[j],fc=C[[0,2,4,7,9][j]],ec="none"))
        ax.text(.806,ry[j]+right[j]/2,label,ha="left",va="center",fontsize=13)
    ax.set(xlim=(0,1),ylim=(1.06,0));ax.axis("off")
    data=pd.DataFrame([{"branch":label,"category":cat,"mean_weekly_crossings":values[i,j],
                        "complete_weeks":len(z),"start":str(z.index.min().date()),"end":str(z.index.max().date())}
                       for i,(_,label) in enumerate(branches) for j,(_,cat) in enumerate(categories)])
    source("02_directional_crossings",data)
    save(fig,"02_directional_crossings","alluvial",
         f"公开船闸通过事件的构成。流带宽度为 2020 年以后三个断面与五种方向装载类别共同非缺失周的周均通过数，共 {len(z)} 周。数据源为 Mississippi Locks 27、Ohio 历史接续系列和 Arkansas Lock 1。左端为观测系列，右端为事件类别；不是起讫地货流，也不能将三个断面相加解释成独立船数。",
         ["data/processed/flow_series.csv"])

def seasonal_calendar(flow):
    z=flow[flow.index>="2006-01-01"].copy()
    iso=z.index.isocalendar();z["year"]=iso.year.astype(int);z["week"]=iso.week.astype(int)
    assert not z.duplicated(["year","week"]).any()
    matrices=[z.pivot_table(index="year",columns="week",values=f"{b}_up_empty",aggfunc="mean").reindex(index=range(2006,2027),columns=range(1,54)) for b in ["miss","ohio","ark"]]
    vmax=max(np.nanmax(a.to_numpy()) for a in matrices)
    fig,axes=plt.subplots(1,3,figsize=(12,6.5),sharey=True,layout="constrained");norm=PowerNorm(.60,vmin=0,vmax=vmax)
    for ax,matrix,label in zip(axes,matrices,["A  Mississippi","B  Ohio","C  Arkansas"]):
        im=ax.imshow(matrix,aspect="auto",cmap=CMAP,norm=norm,interpolation="nearest",extent=(.5,53.5,2026.5,2005.5))
        ax.set_xticks([1,13,26,39,52]);ax.set_yticks([2006,2010,2014,2018,2022,2026]);ax.set_xlabel("Week")
        ax.set_ylim(2026.5,2003.8);panel(ax,label);numeric(ax)
        for spine in ax.spines.values():spine.set_visible(False)
    axes[0].set_ylabel("Year");colorbar(fig,im,axes,"Upbound empty crossings")
    source("03_seasonal_calendar",z[["year","week","miss_up_empty","ohio_up_empty","ark_up_empty"]].reset_index())
    save(fig,"03_seasonal_calendar","calendar_heatmap",
         "三条观测系列的返空季节日历。每格为对应 ISO 年周的上行空驳通过事件，2006—2026 年，不插补空白。年与周统一使用 ISO 口径，已断言不存在跨年周编号重复。相同色标用于三幅子图；色值采用指数 0.60 的幂归一化以保留低值层次，最大值未经截断。",
         ["data/processed/flow_series.csv"])

def basis_ridges(test):
    z=test[test.location.eq("St. Louis")].drop_duplicates("row_id").copy();z["year"]=z.date.dt.year
    grid=np.linspace(min(-60,z.basis.min()*100-5),max(100,z.basis.max()*100+5),600)
    fig,axes=plt.subplots(1,2,figsize=(11.7,6.3),sharex=True,sharey=True,layout="constrained")
    years=sorted(z.year.unique());rows=[]
    for ax,h in zip(axes,[1,3]):
        for i,year in enumerate(years[::-1]):
            values=z[(z.horizon==h)&z.year.eq(year)].basis.to_numpy()*100
            density=gaussian_kde(values)(grid);height=density/density.max()*1.30
            col=C[round((year-years[0])/(years[-1]-years[0])*9)]
            ax.fill_between(grid,i,i+height,color=col,alpha=.93,lw=.7,edgecolor="white",zorder=i+1)
            ax.plot(grid,i+height,color="black",lw=.45,zorder=i+2)
            rows.extend({"horizon":h,"year":year,"basis_percent":x,"density":d} for x,d in zip(grid,density))
        ax.axvline(0,color="black",lw=.65,ls="--",zorder=20)
        ax.set_yticks(range(7),[str(y) for y in years[::-1]]);ax.set_ylim(-.15,8.2)
        ax.set_xlabel("Delivery premium percent");ax.set_xticks([-50,0,50,100,150,200]);ax.xaxis.set_major_formatter(INTEGER)
        panel(ax,f"{'A' if h==1 else 'B'}  {h} month")
        for spine in ax.spines.values():spine.set_visible(False)
        ax.tick_params(axis="y",length=0,pad=7)
    source("04_basis_ridges",pd.DataFrame(rows))
    save(fig,"04_delivery_premium_ridges","ridgeline_density",
         "Saint Louis 各测试报价年的实际交割溢价分布。溢价为交割月现货均值除以当时远期报价减一；每个年份核密度按自身峰值归一化，山脊高度不表示样本量。全部年份与观测保留，曲线为 Scott 带宽 KDE。",
         ["outputs/tables/predictions_v2.parquet"])

def bootstrap_distributions(test):
    primary=test[test.location.eq("St. Louis")]
    paired=pd.read_csv(ROOT/"outputs/tables/main_paired_v2.csv")
    fig,axes=plt.subplots(2,2,figsize=(11.8,7.2),sharex=True,sharey=True,layout="constrained")
    rows=[];all_boots=[]
    for h,family in [(1,"ridge"),(1,"hgb"),(3,"ridge"),(3,"hgb")]:
        z=primary[(primary.horizon==h)&primary.family.eq(family)]
        a=z[z.variant.eq("full")].set_index("row_id").sort_index();b=z[z.variant.eq("base")].set_index("row_id").sort_index()
        assert a.index.equals(b.index)
        d=pd.DataFrame({"period":a.period,"v":a.cost-b.cost}).groupby("period").v.agg(["sum","count"]).sort_index()
        sums=d["sum"].to_numpy();counts=d["count"].to_numpy();rng=np.random.default_rng(SEED+3);boots=[]
        for _ in range(1000):
            starts=rng.integers(0,len(sums),size=int(np.ceil(len(sums)/3)))
            indices=np.concatenate([np.arange(s,s+3)%len(sums) for s in starts])[:len(sums)]
            boots.append(sums[indices].sum()/counts[indices].sum())
        boots=np.array(boots)
        expected=paired[(paired.market=="St. Louis")&(paired.horizon==h)&paired.family.eq(family)&paired.metric.eq("cost")&paired.block_months.eq(3)].iloc[0]
        assert np.allclose(np.quantile(boots,[.025,.975]),[expected.ci_low,expected.ci_high],rtol=0,atol=1e-12)
        all_boots.append((h,family,boots*100,expected.full_minus_base*100))
        rows.extend({"horizon":h,"family":family,"replicate":i,"mean_change_cents":v*100} for i,v in enumerate(boots))
    lo=min(a.min() for _,_,a,_ in all_boots);hi=max(a.max() for _,_,a,_ in all_boots);grid=np.linspace(lo-10,hi+10,600)
    for i,(h,family,boots,mean) in enumerate(all_boots):
        ax=axes.flat[i];density=gaussian_kde(boots)(grid);density=density/density.max()*100
        ax.fill_between(grid,0,density,where=grid<=0,color=C[0],alpha=.88,interpolate=True)
        ax.fill_between(grid,0,density,where=grid>=0,color=C[5],alpha=.88,interpolate=True)
        ax.plot(grid,density,color="black",lw=.6);ax.axvline(0,color="black",lw=.7,ls="--")
        ax.axvline(mean,color="black",lw=1.3)
        ax.set_yticks([0,50,100]);ax.set_ylim(0,135);numeric(ax)
        panel(ax,f"{chr(65+i)}  {h} month {family.upper()}")
        if i>=2:ax.set_xlabel("Cost change cents per short ton")
        if i%2==0:ax.set_ylabel("Relative density")
    source("07_block_bootstrap_draws",pd.DataFrame(rows))
    save(fig,"07_incremental_cost_distributions","bootstrap_density",
         "返空信息相对于同算法控制模型的平均报价采购成本差。按原实验相同的 3 个交割月循环移动区块、相同种子重建 1000 次抽样，已逐一核对原表 95％ 区间端点一致。曲线为抽样均值 KDE，峰值各自归一化为 100；黑实线为原始均值，黑虚线为零。负值有利于返空模型，正值不利；此图不是后验概率，也不是新增测试。",
         ["outputs/tables/predictions_v2.parquet","outputs/tables/main_paired_v2.csv"])

def annual_bubbles():
    z=pd.read_csv(ROOT/"outputs/tables/main_year_metrics_v2.csv")
    wide=z.pivot(index=["horizon","family","location","quote_year"],columns="variant",values="cost")
    change=((wide.full-wide.base)*100).rename("cost_change_cents").reset_index()
    vmax=float(np.abs(change.cost_change_cents).max());norm=TwoSlopeNorm(vmin=-vmax,vcenter=0,vmax=vmax)
    markets=["Twin Cities","Mid-Mississippi","Lower Illinois","St. Louis","Cincinnati","Cairo-Memphis"]
    labels=["Twin Cities","Mid Mississippi","Lower Illinois","Saint Louis","Cincinnati","Cairo Memphis"]
    fig,axes=plt.subplots(2,2,figsize=(12,8),sharex=True,sharey=True,layout="constrained")
    for i,(h,family) in enumerate([(1,"ridge"),(1,"hgb"),(3,"ridge"),(3,"hgb")]):
        ax=axes.flat[i];a=change[(change.horizon==h)&change.family.eq(family)].copy();a["y"]=a.location.map({m:j for j,m in enumerate(markets)})
        sc=ax.scatter(a.quote_year,a.y,s=4+650*np.abs(a.cost_change_cents)/vmax,c=a.cost_change_cents,cmap=DIV,norm=norm,ec="black",lw=.3)
        ax.set_yticks(range(6),labels);ax.set_xticks(range(2020,2027));ax.set_xlim(2019.45,2026.55);ax.set_ylim(5.6,-1.2)
        ax.grid(color="#e8ede7",lw=.6);ax.set_axisbelow(True);ax.xaxis.set_major_formatter(INTEGER)
        panel(ax,f"{chr(65+i)}  {h} month {family.upper()}")
        if i>=2:ax.set_xlabel("Quote year")
    colorbar(fig,sc,axes,"Cost change cents per short ton")
    source("08_market_year_cost_changes",change)
    save(fig,"08_market_year_cost_mosaic","bubble_matrix",
         "市场与年份异质性。圆的颜色为加返空模型减控制模型的平均成本差，圆面积为 4 加 650 乘绝对差除以全图最大绝对差，便于识别大幅变化；零点为白色，不同子图使用共同对称色标。全部测试年份与六个市场均列出，不以局部有利年度代表总体效果。",
         ["outputs/tables/main_year_metrics_v2.csv"])

def policy_ecdfs(test):
    z=test[test.location.eq("St. Louis")&test.family.eq("hgb")]
    fig,axes=plt.subplots(1,2,figsize=(11.7,5.4),sharex=True,sharey=True,layout="constrained");rows=[]
    for ax,h in zip(axes,[1,3]):
        a=z[z.horizon==h];base=a[a.variant.eq("base")].sort_values("row_id");full=a[a.variant.eq("full")].sort_values("row_id")
        assert base.row_id.tolist()==full.row_id.tolist()
        policies=[("Spot",base.target,C[2]),("Forward",base.forward,C[4]),("Equal split",(base.target+base.forward)/2,C[8]),
                  ("Controls",base.cost,C[0]),("Returns",full.cost,C[5])]
        for name,costs,col in policies:
            x=np.sort(np.asarray(costs));y=np.arange(1,len(x)+1)/len(x)*100
            ax.step(x,y,where="post",color=col,lw=1.8,label=name)
            rows.extend({"horizon":h,"policy":name,"cost":xx,"cumulative_percent":yy} for xx,yy in zip(x,y))
        ax.set_ylim(0,116);ax.set_xlabel("Quoted cost USD per short ton");numeric(ax)
        panel(ax,f"{'A' if h==1 else 'B'}  {h} month");ax.grid(axis="y",alpha=.15)
    axes[0].set_ylabel("Cumulative percent");axes[0].legend(frameon=False,loc="center right",fontsize=10)
    source("09_policy_cost_ecdfs",pd.DataFrame(rows))
    save(fig,"09_policy_cost_distributions","empirical_cdf",
         "Saint Louis 五类政策的报价采购成本完整经验分布。每条阶梯来自三百余个同一测试报价；控制与返空曲线均使用 HGB，同一报价的全现货、全远期、等比例政策不重新拟合。这里绘制所有成本，不截除高成本尾部。报价成本不含实测执行限制。",
         ["outputs/tables/predictions_v2.parquet"])

def risk_cloud():
    z=pd.read_csv(ROOT/"outputs/tables/risk_metrics_v2.csv");z=z[z.location.eq("St. Louis")]
    fig,axes=plt.subplots(1,2,figsize=(11.8,5.3),layout="constrained");norm=matplotlib.colors.Normalize(25,100)
    for ax,h in zip(axes,[1,3]):
        a=z[z.horizon==h];points=a[["mean_cost","cvar90"]].to_numpy()*100;hull=ConvexHull(points)
        ax.fill(points[hull.vertices,0],points[hull.vertices,1],color=C[3],alpha=.055,zorder=0)
        for variant,marker in [("base","o"),("full","D")]:
            b=a[a.variant.eq(variant)]
            sc=ax.scatter(b.mean_cost*100,b.cvar90*100,c=b.q_mean*100,cmap=CMAP,norm=norm,
                          s=68,marker=marker,ec="black",lw=.5,alpha=.9,zorder=3)
        ax.set_xlabel("Mean cost cents per short ton");ax.set_ylabel("Tail cost cents per short ton")
        ax.margins(x=.12,y=.22);numeric(ax);ax.grid(alpha=.14);panel(ax,f"{'A' if h==1 else 'B'}  {h} month")
        ax.legend(handles=[Line2D([],[],marker=m,lw=0,ms=6,mfc="white",mec="black",label=l) for m,l in [("o","Controls"),("D","Returns")]],
                  frameon=False,loc="lower right")
    colorbar(fig,sc,axes,"Forward share percent",ticks=[25,50,75,100])
    source("10_risk_scenarios",z)
    save(fig,"10_procurement_scenario_cloud","scenario_scatter",
         "全部预定风险情景的均值与尾部成本云。每个预测期共 72 个政策点，来自两个特征版本、4 个风险权重、3 个预留摩擦和 3 个远期费用水平。颜色为样本平均预订比例，尾部为 CVaR90。淡色包络仅是这些点的几何凸包，不表示置信区间或可行政策的插值，重合点不人为扰动。",
         ["outputs/tables/risk_metrics_v2.csv"])

def robustness_intervals():
    files=["main_paired_v2.csv","robust_paired_v2.csv","ridge_robust_paired_v2.csv"]
    z=pd.concat([pd.read_csv(ROOT/"outputs/tables"/f) for f in files],ignore_index=True)
    z=z[z.market.eq("St. Louis")&z.metric.eq("cost")&z.block_months.eq(3)].copy()
    labels={"six_markets":"Main","lag12":"Lag 12 days","lag19":"Lag 19 days","rolling10y":"Rolling window",
            "no_hydrology":"No hydrology","matched_returns":"Matched branch","year_old_returns":"52 prior quotes",
            "ridge_lag12":"Lag 12 days","ridge_lag19":"Lag 19 days","ridge_rolling10y":"Rolling window"}
    keys=[("ridge","six_markets"),("ridge","ridge_lag12"),("ridge","ridge_lag19"),("ridge","ridge_rolling10y"),
          ("hgb","six_markets"),("hgb","lag12"),("hgb","lag19"),("hgb","rolling10y"),("hgb","no_hydrology"),
          ("hgb","matched_returns"),("hgb","year_old_returns")]
    fig,axes=plt.subplots(1,2,figsize=(12,6.9),sharey=True,sharex=True,layout="constrained")
    lim=max(abs(z.ci_low).max(),abs(z.ci_high).max())*112
    for ax,h in zip(axes,[1,3]):
        a=z[z.horizon==h].set_index(["family","tag"])
        for i,key in enumerate(keys):
            row=a.loc[key];col=C[0] if key[0]=="ridge" else C[5]
            ax.plot([row.ci_low*100,row.ci_high*100],[i,i],color=col,lw=3,solid_capstyle="round")
            ax.scatter(row.full_minus_base*100,i,s=44,c=col,ec="black",lw=.5,zorder=3)
        ax.axvline(0,color="black",ls="--",lw=.8);ax.axhline(3.5,color="#dce1df",lw=.7)
        ax.set_yticks(range(len(keys)),[f"{f.upper()}  {labels[t]}" for f,t in keys]);ax.set_ylim(10.7,-1.6)
        ax.set_xlim(-lim,lim);ax.set_xlabel("Cost change cents per short ton");ax.xaxis.set_major_formatter(INTEGER)
        ax.grid(axis="x",alpha=.14);panel(ax,f"{'A' if h==1 else 'B'}  {h} month")
    source("11_robustness_intervals",z)
    save(fig,"11_robustness_intervals","interval_forest",
         "相同原始结果上的主比较与发布时间、训练窗口、水文、匹配支流和旧信号检查。圆点为返空减控制的均值成本差，横段为 3 个交割月区块的 95％ 区间。52 prior quotes 指 52 个历史有效报价行，不等同于精确一年。两幅子图均为区间图；正负及跨零结果完整保留。",
         [f"outputs/tables/{f}" for f in files])

def calibration_fans(predictions):
    z=predictions[predictions.location.eq("St. Louis")&predictions.family.eq("hgb")&predictions.variant.eq("full")]
    expected=pd.read_csv(ROOT/"outputs/tables/calibration_v2.csv");records=[]
    for h,group in z.groupby("horizon"):
        group=group.sort_values("decision_at").copy();group["score"]=np.abs(group.basis-group.pred_basis)
        adaptive=None;seen=set()
        for _,row in group[group.split.eq("test")].iterrows():
            eligible=group[group.mature_at<row.decision_at].sort_values("decision_at")
            periods=sorted(eligible.period.unique())[-52:];eligible=eligible[eligible.period.isin(periods)]
            if len(periods)<24:continue
            if adaptive is None:adaptive=float(np.quantile(eligible.score,.9));seen=set(eligible.row_id)
            for _,past in eligible.iterrows():
                if past.row_id not in seen:
                    adaptive=max(.001,adaptive+.025*(float(past.score>adaptive)-.1));seen.add(past.row_id)
            records.append({"date":row.date,"horizon":h,"error":(row.basis-row.pred_basis)*100,
                            "rolling":float(np.quantile(eligible.score,.9))*100,"online_sgd":adaptive*100})
    data=pd.DataFrame(records)
    for h,a in data.groupby("horizon"):
        for method in ["rolling","online_sgd"]:
            target=expected[(expected.horizon==h)&expected.location.eq("St. Louis")&expected.variant.eq("full")&expected.method.eq(method)].iloc[0]
            assert abs((a.error.abs()<=a[method]).mean()-target.coverage)<1e-12
            assert abs(2*a[method].mean()/100-target.mean_width)<1e-12
    fig,axes=plt.subplots(2,1,figsize=(11.8,7.3),sharex=True,layout="constrained")
    for ax,h in zip(axes,[1,3]):
        a=data[data.horizon==h];dates=a.date.to_numpy()
        ax.fill_between(dates,-a["rolling"].to_numpy(),a["rolling"].to_numpy(),color=C[0],alpha=.22,lw=0)
        ax.fill_between(dates,-a.online_sgd.to_numpy(),a.online_sgd.to_numpy(),color=C[6],alpha=.36,lw=0)
        ax.plot(dates,a.error,color="black",lw=.7)
        ax.axhline(0,color="black",lw=.5,ls="--");ax.yaxis.set_major_formatter(INTEGER);ax.set_ylabel("Realized error percent")
        ax.margins(y=.28);panel(ax,f"{'A' if h==1 else 'B'}  {h} month")
        ax.xaxis.set_major_locator(matplotlib.dates.YearLocator());ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y"))
    axes[0].legend(handles=[Patch(fc=C[0],alpha=.4,label="Rolling"),Patch(fc=C[6],alpha=.6,label="Online"),
                           Line2D([],[],color="black",lw=.8,label="Error")],frameon=False,ncol=3,loc="lower right")
    axes[1].set_xlabel("Quote year");source("12_delayed_calibration_paths",data)
    save(fig,"12_delayed_feedback_calibration","uncertainty_ribbon",
         "HGB 返空版本在 Saint Louis 的完整延迟反馈校准轨迹。黑线为实际 basis 减预测 basis，色带为滚动和标量在线更新得到的对称误差区间。按原实验代码的成熟标签与 52 个交割月窗口重建，已核对两个方法、两个预测期的覆盖率与平均宽度均与原表一致。名义 90％ 不等于条件覆盖保证。",
         ["outputs/tables/predictions_v2.parquet","outputs/tables/calibration_v2.csv"])

def return_hexbins(test,panel_data):
    z=test[test.location.eq("St. Louis")].drop_duplicates("row_id").merge(
        panel_data[["row_id","empty_miss_up_empty_log"]],on="row_id",validate="one_to_one")
    z["return_crossings"]=np.expm1(z.empty_miss_up_empty_log);z["basis_percent"]=z.basis*100
    z=z.dropna(subset=["return_crossings","basis_percent"])
    fig,axes=plt.subplots(1,2,figsize=(11.8,5.2),sharex=True,sharey=True,layout="constrained")
    extent=[0,np.ceil(z.return_crossings.max()/100)*100,-60,200];plots=[]
    for ax,h in zip(axes,[1,3]):
        a=z[z.horizon==h]
        hb=ax.hexbin(a.return_crossings,a.basis_percent,gridsize=(23,19),mincnt=1,extent=extent,
                     cmap=CMAP,linewidths=.3,edgecolors="white")
        plots.append(hb);numeric(ax);ax.set_xlabel("Available empty crossings");ax.set_ylim(-60,228)
        ax.axhline(0,color="black",lw=.6,ls="--");panel(ax,f"{'A' if h==1 else 'B'}  {h} month")
    norm=LogNorm(1,max(max(hb.get_array()) for hb in plots))
    for hb in plots:hb.set_norm(norm)
    axes[0].set_ylabel("Delivery premium percent")
    colorbar(fig,plots[0],axes,"Quotes",ticks=[x for x in [1,2,4,8,16,32] if x<=norm.vmax])
    source("05_return_hexbin_observations",z[["row_id","date","horizon","return_crossings","basis_percent"]])
    save(fig,"05_returns_and_delivery_premium","hexagonal_density",
         "可用返空观测与后续交割溢价的联合分布。横轴由预测样本中的 Mississippi 返空 log1p 特征逆变换，保留原有发布时间假设；每个六边形为报价条数，色标对数化。两幅使用同样分箱与色标。相关图不识别因果效应，也不把通过数解释为企业可用库存。",
         ["outputs/tables/predictions_v2.parquet","data/processed/panel_lag5.parquet"])

def error_violins(test):
    markets=["Twin Cities","Mid-Mississippi","Lower Illinois","St. Louis","Cincinnati","Cairo-Memphis"]
    labels=["Twin Cities","Mid Mississippi","Lower Illinois","Saint Louis","Cincinnati","Cairo Memphis"]
    z=test.copy();z["error_percent"]=(z.pred_basis-z.basis)*100;z["compressed_error"]=np.arcsinh(z.error_percent/15)
    ticks=np.array([-600,-200,-50,0,50,100]);positions=np.arcsinh(ticks/15)
    fig,axes=plt.subplots(2,2,figsize=(12,8.2),sharex=True,sharey=True,layout="constrained")
    for i,(h,family) in enumerate([(1,"ridge"),(1,"hgb"),(3,"ridge"),(3,"hgb")]):
        ax=axes.flat[i];a=z[(z.horizon==h)&z.family.eq(family)]
        sns.violinplot(data=a,x="compressed_error",y="location",hue="variant",order=markets,hue_order=["base","full"],
                       split=True,inner="quartile",cut=0,bw="scott",scale="width",palette=[C[0],C[5]],linewidth=.65,ax=ax)
        ax.legend_.remove();ax.axvline(0,color="black",lw=.6,ls="--");ax.set(xlabel="",ylabel="")
        ax.set_xticks(positions,[str(t) for t in ticks]);ax.set_yticklabels(labels);ax.set_ylim(5.7,-1.15)
        panel(ax,f"{chr(65+i)}  {h} month {family.upper()}")
        if i>=2:ax.set_xlabel("Prediction error percent")
    axes[0,0].legend(handles=[Patch(fc=C[0],label="Controls"),Patch(fc=C[5],label="Returns")],frameon=False,
                     loc="upper right",ncol=2,fontsize=9)
    source("06_prediction_errors",z[["row_id","horizon","location","family","variant","error_percent","compressed_error"]])
    save(fig,"06_prediction_error_violins","split_violin",
         "六个市场、两个预测期和两种算法的归一化预测误差。紫色半小提琴为控制模型，绿色为加返空特征；内部短线为分位数。误差定义为预测 basis 减实际 basis。为完整展示极端误差且不裁掉观测，横坐标采用 asinh（误差百分点／15），刻度仍标原始百分点，密度在该变换尺度计算。每个子图均为同种小提琴图。",
         ["outputs/tables/predictions_v2.parquet"])

def conserved_asset_flows(theory):
    witness=theory["grain_first_witness"]
    assert witness["loaded_lag"]==witness["empty_lag"]==1
    fig,axes=plt.subplots(2,1,figsize=(12,7.6),layout="constrained");rows=[]
    for ax,key,title in zip(axes,["grain_first_path","optimal_path"],["A  Grain priority","B  Look ahead"]):
        path=witness[key];stocks=[np.array([0,2],dtype=int)]
        for x,v,b in path:
            e,d=stocks[-1];assert x<=e and v<=d
            stocks.append(np.array([e-x+v,d-v+x]))
        assert all(sum(s)==2 for s in stocks)
        xs=np.linspace(.16,.95,7);centres=[.67,.23];scale=.115
        for t,(x,v,backlog) in enumerate(path):
            e,d=stocks[t];matrix=np.array([[e-x,x],[v,d-v]])
            left=np.array(centres)-stocks[t]*scale/2;right=np.array(centres)-stocks[t+1]*scale/2
            for i in range(2):
                for j in range(2):
                    n=matrix[i,j]
                    if n:
                        col=C[0] if (i,j)==(0,1) else C[5] if (i,j)==(1,0) else C[2]
                        ribbon(ax,xs[t]+.008,xs[t+1]-.008,left[i],right[j],n*scale,col,.8 if i!=j else .16)
                        left[i]+=n*scale;right[j]+=n*scale
            rows.append({"policy":key,"period":t+1,"upstream_start":e,"downstream_start":d,"loaded":x,"empty":v,"backlog_after":backlog})
        for x,stock in zip(xs,stocks):
            for i,n in enumerate(stock):
                if n:
                    ax.add_patch(Rectangle((x-.008,centres[i]-n*scale/2),.016,n*scale,fc=C[0] if i==0 else C[4],ec="white",lw=.4,zorder=4))
                    ax.text(x,centres[i],str(n),ha="center",va="center",color="white",fontsize=10,zorder=5)
        ax.text(.025,.67,"Upstream",va="center",fontsize=11);ax.text(.025,.23,"Downstream",va="center",fontsize=11)
        for t,x in enumerate(xs):ax.text(x,.015,str(t),ha="center",va="center",fontsize=10)
        ax.set(xlim=(0,1),ylim=(-.03,1));ax.axis("off");panel(ax,title)
    source("13_conserved_fleet_paths",pd.DataFrame(rows))
    save(fig,"13_conserved_asset_circulation","time_expanded_alluvial",
         "两艘驳船反例的时间展开流带。两幅均画相同船队从上游与下游可用状态之间的逐期转移，绿色为返空、紫色为重载下行、淡蓝为留置，宽度为驳船数；节点内白字为可用数量。起点相同且任一截面始终为两艘，不存在新增资产。通行能力为（1，2，0，1，2，0），需求为（2，0，0，2，0，0）；原模型目标值为 grain priority 30、look ahead 19，不是实测美元节约。",
         ["outputs/tables/theory_checks.json"])

def dp_regimes():
    z=pd.read_csv(ROOT/"outputs/tables/fleet_dp_grid.csv");z["gap"]=z.grain_first-z.optimal
    capacities=list(z.capacity.unique());arrivals=list(z.arrivals.unique())
    assert len(z)==720 and z.gap.ge(-1e-10).all() and z.gap.gt(1e-10).sum()==110
    positive=LinearSegmentedColormap.from_list("positive_gap",["white",*C],256)
    fig,axes=plt.subplots(1,2,figsize=(12,7.4),sharey=True,layout="constrained")
    for ax,fleet in zip(axes,[2,4]):
        a=z[z.fleet==fleet];up=sorted(a.initial_up.unique())
        index=pd.MultiIndex.from_product([up,[1,2],arrivals],names=["initial_up","loaded_lag","arrivals"])
        columns=pd.MultiIndex.from_product([capacities,[1,2,3]],names=["capacity","empty_lag"])
        matrix=a.pivot(index=["initial_up","loaded_lag","arrivals"],columns=["capacity","empty_lag"],values="gap").reindex(index=index,columns=columns)
        assert matrix.notna().all().all()
        im=ax.imshow(matrix,cmap=positive,vmin=0,vmax=z.gap.max(),aspect="auto",interpolation="nearest")
        for x in [2.5,5.5,8.5,11.5]:ax.axvline(x,color="black",lw=.6)
        for y in [3.5,7.5,11.5,15.5,19.5]:ax.axhline(y,color="white",lw=1)
        ax.set_xticks([1,4,7,10,13],["111111","222222","202020","120120","211021"],rotation=35,ha="right")
        ax.set_yticks([1.5,5.5,9.5,13.5,17.5,21.5],[f"Up {u} lag {l}" for u in up for l in [1,2]])
        ax.set_ylim(23.5,-3.7);ax.set_xlabel("Passage capacity sequence");panel(ax,f"{'A' if fleet==2 else 'B'}  Fleet {fleet}")
        ax.tick_params(length=0)
    colorbar(fig,im,axes,"Priority cost gap model units");source("14_fleet_regime_cases",z)
    save(fig,"14_fleet_regime_lattice","regime_heatmap",
         "全部 720 个守恒船队有限实验。颜色为 grain first 减最优策略的目标差，白色为零，110 格为严格正值。两幅对应船队 2 与 4；每组纵向四行是四种原定需求，组标签为初始上游资产与重载行程期；每组三列为返空时长 1、2、3。横轴六位数字依次表示六期通行能力。展示全部格点，不仅展示优先级反转案例；模型单位不作实测成本解释。",
         ["outputs/tables/fleet_dp_grid.csv"])

def information_surface():
    prior=np.linspace(.005,.995,151);accuracy=np.linspace(.5,1,151);p,a=np.meshgrid(prior,accuracy)
    p1=p*a+(1-p)*(1-a);p0=1-p1
    mu1=(20*p*a+8*(1-p)*(1-a))/p1;mu0=(20*p*(1-a)+8*(1-p)*a)/p0
    value=np.minimum(14,8+12*p)-(p1*np.minimum(14,mu1)+p0*np.minimum(14,mu0))
    assert value.min()>-1e-10 and value.max()<=3+1e-10
    fig=plt.figure(figsize=(10.5,7.2),layout="constrained");ax=fig.add_subplot(111,projection="3d")
    surf=ax.plot_surface(p*100,a*100,value*100,cmap=CMAP,rstride=3,cstride=3,linewidth=.2,edgecolor="white",antialiased=True,alpha=.98)
    ax.view_init(elev=27,azim=-132);ax.set_box_aspect((1.25,1,.7));ax.set_zlim(0,320)
    ax.set_xlabel("High spot percent",labelpad=11);ax.set_ylabel("Signal accuracy percent",labelpad=13)
    ax.set_xticks([0,25,50,75,100]);ax.set_yticks([50,75,100]);ax.set_zticks([0,100,200,300])
    for axis in [ax.xaxis,ax.yaxis,ax.zaxis]:axis.set_major_formatter(INTEGER);axis.pane.fill=False
    colorbar(fig,surf,ax,"Value cents per unit",ticks=[0,100,200,300],shrink=.6,pad=.05)
    source("15_information_surface",pd.DataFrame({"prior_percent":p.ravel()*100,"accuracy_percent":a.ravel()*100,"value_cents":value.ravel()*100}))
    save(fig,"15_information_value_surface","theory_surface",
         "明确有限理论例子的连续参数曲面，不是拟合的实证绩效。现货状态为 8 与 20、已知远期为 14，横轴为高现货状态的先验概率，另一轴为二元对称信号准确率；纵轴为最优利用信息前后的期望成本差。网格为 151×151，最优值差均非负；曲面的零区域说明信息不足以改变采购选择时没有决策价值。此为标准信息价值性质的展示，不宣称原创定理。",
         ["reports/DERIVATION_PACKAGE.md","code/07_figures.py explicit finite example"])

def reservation_regions():
    empty=np.linspace(0,1,181);friction=np.linspace(.3,8,181);e,k=np.meshgrid(empty,friction)
    fixed=np.clip((2-e)/k,0,1)*100;responsive=np.clip((2+e)/k,0,1)*100
    fig,axes=plt.subplots(1,2,figsize=(11.8,5.6),sharex=True,sharey=True,layout="constrained")
    for ax,values,label,sign in zip(axes,[fixed,responsive],["A  Fixed forward","B  Responsive forward"],[-1,1]):
        im=ax.contourf(e*100,k*100,values,levels=np.arange(0,101,5),cmap=CMAP,vmin=0,vmax=100)
        lines=ax.contour(e*100,k*100,values,levels=[20,40,60,80],colors="black",linewidths=.6)
        label_positions=[(65,100*(2+sign*.65)/(level/100)) for level in [20,40,60,80]
                         if 30<100*(2+sign*.65)/(level/100)<800]
        ax.clabel(lines,fmt=lambda x:str(int(x)),inline=True,fontsize=10,colors="black",manual=label_positions)
        ax.set_xlabel("Empty state index percent");numeric(ax);panel(ax,label)
    axes[0].set_ylabel("Reservation friction cents per unit")
    colorbar(fig,im,axes,"Optimal forward share percent",ticks=[0,25,50,75,100])
    source("16_reservation_regions",pd.DataFrame({"empty_index_percent":e.ravel()*100,"friction_cents":k.ravel()*100,
                                                 "fixed_forward_percent":fixed.ravel(),"responsive_forward_percent":responsive.ravel()}))
    save(fig,"16_reservation_decision_regions","filled_contour",
         "预订决策比较静态的两个理论区域图，均为同一类等值填色。假设风险调整现货为 12−e，固定远期为 10，响应远期为 10−2e；二次摩擦系数在 0.3—8 范围取网格。最优预订比例为 clip（现货风险值减远期，再除以摩擦，0，1）。同样返空状态改善，在远期响应不同情况下可以对应相反预订方向，不据此估计实际业务效应。",
         ["reports/DERIVATION_PACKAGE.md","outputs/tables/theory_checks.json"])

def finish():
    assert len(FIGS)==16
    with PdfPages(ROOT/"outputs/Barge_Return_Evidence_Atlas_20261212.pdf") as pdf:
        for row in FIGS:pdf.savefig(row["figure"],bbox_inches="tight")
    sheet=Image.new("RGB",(2640,1920),"white");draw=ImageDraw.Draw(sheet);font=ImageFont.truetype(FONT,30)
    for i,row in enumerate(FIGS):
        thumb=ImageOps.contain(Image.open(FIGDIR/(row["name"]+".png")).convert("RGB"),(640,432),Image.Resampling.LANCZOS)
        x=(i%4)*660;y=(i//4)*480;sheet.paste(thumb,(x+(660-thumb.width)//2,y+35+(435-thumb.height)//2))
        draw.text((x+15,y+2),f"{i+1:02d}",font=font,fill="black")
    sheet.save(ROOT/"outputs/Barge_Return_Visual_Index_20261212.jpg",quality=95)
    captions=["# 图册说明与数据对应\n", "所有图内字体为 Times New Roman，文字为黑色或白色。按用户提供圆点实际取色，未采用与圆点不一致的十六进制印刷标签。单图均提供 PDF、SVG 和 300 dpi PNG；图内无长标题及页脚，说明统一列于本文件。\n",
              "色卡："+"、".join(C)+"。地图底色、网格、零值白色与透明叠加为辅助，不额外编码数据类别。\n",
              "所有数字结果仍来自同一组已完成的 v2 实验。本轮只改视觉呈现并重建作图所需统计，没有重新训练或挑选有利结果。\n"]
    manifest=[]
    for i,row in enumerate(FIGS):
        captions.append(f"## {i+1:02d}　{row['name']}\n\n{row['caption']}\n\n图型：{row['type']}。数据依据："+"；".join(f"`{s}`" for s in row["sources"])+"。\n")
        manifest.append({k:v for k,v in row.items() if k!="figure"})
        plt.close(row["figure"])
    (ROOT/"reports/FIGURE_CAPTIONS_ZH.md").write_text("\n".join(captions),encoding="utf-8")
    save_json("outputs/tables/figure_manifest.json",manifest)
    save_json("outputs/logs/visual_style_checks.json",{"figures":16,"font":"Times New Roman","font_file":FONT,
        "palette":C,"figure_text_black_or_white":True,"no_period_or_vertical_bar_in_figure_text":True,
        "png_dpi":300,"multi_panel_types_uniform_by_construction":True,"rendered_text_items":sum(len(r["texts"]) for r in FIGS),
        "figure_types":[r["type"] for r in FIGS],"status":"PASS"})
    print("VISUAL ATLAS 16 figures and style checks PASS",flush=True)

def main():
    manifest=json.loads((ROOT/"data/visual/manifest.json").read_text())
    for row in manifest:assert sha256(ROOT/"data/visual"/row["file"])==row["sha256"]
    flow=pd.read_csv(ROOT/"data/processed/flow_series.csv",parse_dates=["date"]).set_index("date")
    predictions=pd.read_parquet(ROOT/"outputs/tables/predictions_v2.parquet")
    test=predictions[predictions.split.eq("test")].copy()
    test["q"]=(test.pred_spot>test.forward).astype(float);test["cost"]=test.q*test.forward+(1-test.q)*test.target
    panel_data=pd.read_parquet(ROOT/"data/processed/panel_lag5.parquet")
    theory=json.loads((ROOT/"outputs/tables/theory_checks.json").read_text())
    river_map();directional_ribbons(flow);seasonal_calendar(flow);basis_ridges(test)
    return_hexbins(test,panel_data);error_violins(test);bootstrap_distributions(test);annual_bubbles()
    policy_ecdfs(test);risk_cloud();robustness_intervals();calibration_fans(predictions)
    conserved_asset_flows(theory);dp_regimes();information_surface();reservation_regions();finish()

if __name__=="__main__":main()
