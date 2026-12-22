"""Three retained geographic figures, using frozen observations and projected vector layers."""
from common import ROOT, cvar, sha256
import os
os.environ["MPLCONFIGDIR"] = str(ROOT / "work/mplconfig")
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager, patheffects
from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm, PowerNorm, to_rgb
from matplotlib.patches import Polygon, Wedge, Circle, Rectangle, Patch
from matplotlib.text import Text
from matplotlib.ticker import FuncFormatter
from matplotlib.cm import ScalarMappable
from pyproj import Transformer
from shapely.geometry import shape
from shapely.ops import transform

FIGDIR = ROOT / "outputs/figures"
SOURCEDIR = FIGDIR / "source_data"
PREVIEW = ROOT / "work/gis_previews"
PREVIEW.mkdir(parents=True, exist_ok=True)
for name in ["times.ttf", "timesbd.ttf", "timesi.ttf", "timesbi.ttf"]:
    font_manager.fontManager.addfont(str(Path("C:/Windows/Fonts") / name))
font_manager.findfont("Times New Roman", fallback_to_default=False)
plt.rcParams.update({
    "font.family": "Times New Roman", "font.size": 9,
    "text.color": "black", "axes.labelcolor": "black", "axes.titlecolor": "black",
    "xtick.color": "black", "ytick.color": "black", "pdf.fonttype": 42,
    "ps.fonttype": 42, "figure.facecolor": "white", "savefig.facecolor": "white",
})
C = json.loads((ROOT / "data/visual/palette.json").read_text())["colors"]
CMAP = LinearSegmentedColormap.from_list("reference_swatches", C, 256)
DIV = LinearSegmentedColormap.from_list("signed_premium", [C[0], C[2], "white", C[4], C[7]], 256)
PROJ = Transformer.from_crs(4326, 5070, always_xy=True)
INV = Transformer.from_crs(5070, 4326, always_xy=True)
HALO = [patheffects.withStroke(linewidth=2.5, foreground="white")]
VISUAL = ROOT / "data/visual"
MANIFEST = []
MARKETS = ["Twin Cities", "Mid-Mississippi", "Lower Illinois", "St. Louis", "Cincinnati", "Cairo-Memphis"]
# Regional anchors position quotations; they are not sampled terminal coordinates or area boundaries.
ANCHORS = {
    "Twin Cities": (-92.9, 44.9), "Mid-Mississippi": (-91.2, 40.6),
    "Lower Illinois": (-90.1, 40.2), "St. Louis": (-90.2, 38.65),
    "Cincinnati": (-84.5, 39.1), "Cairo-Memphis": (-89.6, 36.25),
}
GLYPHS = {
    "Twin Cities": (-95.0, 45.1), "Mid-Mississippi": (-95.0, 41.4),
    "Lower Illinois": (-86.7, 43.8), "St. Louis": (-95.0, 37.7),
    "Cincinnati": (-82.6, 40.6), "Cairo-Memphis": (-85.4, 34.4),
}
LABELS = {m: m.replace("St. Louis", "Saint Louis").replace("-", " ") for m in MARKETS}


def xy(lon, lat):
    return np.array(PROJ.transform(lon, lat))


def geometries(filename, projected=True):
    result = []
    for f in json.loads((VISUAL / filename).read_text())["features"]:
        g = shape(f["geometry"])
        if projected:
            g = transform(PROJ.transform, g)
        result.append((f["properties"], g))
    return result


LAND = geometries("ne_50m_admin_0_countries_study_extent.geojson")
BORDERS = geometries("ne_50m_admin_1_states_provinces_lines_study_extent.geojson")
RIVERS = geometries("ne_10m_rivers_lake_centerlines_study_extent.geojson")
LAKES = geometries("ne_50m_lakes_study_extent.geojson")
WORLD = geometries("ne_110m_admin_0_countries.geojson", projected=False)


def parts(g):
    return list(g.geoms) if hasattr(g, "geoms") else [g]


def polygon(ax, g, **kwargs):
    for p in parts(g):
        if p.geom_type == "Polygon":
            ax.add_patch(Polygon(np.asarray(p.exterior.coords), closed=True, **kwargs))


def line(ax, g, **kwargs):
    for p in parts(g):
        if p.geom_type in ["LineString", "LinearRing"]:
            a = np.asarray(p.coords)
            ax.plot(a[:, 0], a[:, 1], **kwargs)


def scale(ax, length=400, location=(.075, .075), fontsize=8):
    xmin, xmax = ax.get_xlim(); ymin, ymax = ax.get_ylim()
    x = xmin + location[0] * (xmax-xmin); y = ymin + location[1] * (ymax-ymin)
    h = (ymax-ymin)*.0055
    for i in range(2):
        ax.add_patch(Rectangle((x+i*length*500, y), length*500, h,
                               fc="black" if i == 0 else "white", ec="black", lw=.5, zorder=30))
    for dx, label in [(0, "0"), (length*1000, f"{length} km")]:
        ax.text(x+dx, y-h*1.9, label, va="top", ha="center", fontsize=fontsize, zorder=31)


def north(ax, location=(.93, .92), fontsize=9):
    xmin, xmax = ax.get_xlim(); ymin, ymax = ax.get_ylim()
    p = np.array([xmin+location[0]*(xmax-xmin), ymin+location[1]*(ymax-ymin)])
    lon, lat = INV.transform(*p)
    v = xy(lon, lat+.25)-p
    v = v/np.linalg.norm(v)*(ymax-ymin)*.052
    ax.annotate("", xy=p+v, xytext=p, arrowprops={"arrowstyle": "-|>", "color": "black", "lw": .8}, zorder=31)
    ax.text(*(p+v*1.22), "N", ha="center", va="bottom", fontsize=fontsize, zorder=32)


def basemap(ax, extent=(-97.7, 30.5, -80.3, 47.2), detail=False):
    ax.set_facecolor("#f3f7f9")
    for _, g in LAND:
        polygon(ax, g, fc="#f4f5f0", ec="#d4d9d3", lw=.35, zorder=0)
    for _, g in LAKES:
        polygon(ax, g, fc="#e4eef2", ec="white", lw=.3, zorder=1)
    for _, g in BORDERS:
        line(ax, g, color="white", lw=.65 if detail else .45, zorder=2)
    for lon in [-96, -92, -88, -84, -80]:
        lat = np.linspace(28, 48, 70)
        x, y = PROJ.transform(np.full_like(lat, lon), lat)
        ax.plot(x, y, color="#d7dddd", lw=.3, ls=(0, (2, 5)), zorder=1)
    for lat in [32, 36, 40, 44, 48]:
        lon = np.linspace(-98, -79, 70)
        x, y = PROJ.transform(lon, np.full_like(lon, lat))
        ax.plot(x, y, color="#d7dddd", lw=.3, ls=(0, (2, 5)), zorder=1)
    major = {"Mississippi": 1.45, "Ohio": 1.1, "Illinois": .85, "Arkansas": .85, "Missouri": .75, "Tennessee": .7}
    for prop, g in sorted(RIVERS, key=lambda p: p[0].get("name", "") in major):
        name = prop.get("name", "")
        line(ax, g, color=C[2] if name in major else "#b7cbd2",
             lw=major.get(name, .23)*(1.1 if detail else .8), alpha=.82 if name in major else .55,
             solid_capstyle="round", zorder=3)
    left, bottom, right, top = extent
    coords = np.vstack([xy(lon, lat) for lon in [left, right] for lat in [bottom, top]])
    ax.set_xlim(coords[:, 0].min(), coords[:, 0].max())
    ax.set_ylim(coords[:, 1].min(), coords[:, 1].max())
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color("#dce2df"); s.set_linewidth(.5)


def locator(parent):
    ax = parent.inset_axes([.75,.85,.23,.12])
    for _, g in WORLD:
        polygon(ax, g, fc="#e5e9e6", ec="white", lw=.25)
    ax.add_patch(Rectangle((-98, 30), 18, 18, fc=C[4]+"30", ec=C[0], lw=.8))
    ax.set(xlim=(-128, -64), ylim=(22, 54), aspect=1.23)
    ax.axis("off")


def leader(ax, market, radius, font=9):
    a = xy(*ANCHORS[market]); b = xy(*GLYPHS[market])
    v = a-b; end = b+v/np.linalg.norm(v)*radius
    ax.plot([a[0], end[0]], [a[1], end[1]], color="black", lw=.55, zorder=6)
    ax.scatter(*a, s=9, c="black", ec="white", lw=.4, zorder=9)
    ax.text(b[0], b[1]-radius-23000, LABELS[market], ha="center", va="top",
            fontsize=font, zorder=25, path_effects=HALO)
    return b


def colorbar(fig, cmap, norm, rectangle, label, ticks):
    cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=fig.add_axes(rectangle), orientation="horizontal")
    cb.set_ticks(ticks); cb.ax.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: str(int(round(x)))))
    cb.ax.tick_params(length=2.5, labelsize=8, color="black")
    cb.outline.set_linewidth(.4); cb.set_label(label, fontsize=9, color="black", labelpad=3)
    cb.minorticks_off()


def sizelegend(fig, reference, rectangle, values, radius, maximum, label):
    fig.canvas.draw()
    points_per_metre=reference.bbox.width/np.ptp(reference.get_xlim())*72/fig.dpi
    diameters=2*radius*np.sqrt(np.asarray(values)/maximum)*points_per_metre
    ax=fig.add_axes(rectangle);ax.set(xlim=(0,1),ylim=(0,1));ax.axis("off")
    positions=np.linspace(.14,.86,len(values))
    ax.scatter(positions,np.full(len(values),.60),s=diameters**2,
               facecolors="white",edgecolors="black",linewidths=.6,clip_on=False)
    for x,value in zip(positions,values):
        ax.text(x,-.105 if label=="Weekly crossings" else .015,str(value),ha="center",va="bottom",fontsize=8.5)
    ax.text(.5,1.08,label,ha="center",va="bottom",fontsize=8.5)
    assert np.allclose(diameters**2/(np.asarray(values)),diameters[0]**2/values[0])


def save(fig, name, caption, data, description):
    assert len(caption.rstrip(".").split()) <= 25
    fig.canvas.draw()
    texts=[]
    for item in fig.findobj(Text):
        s=item.get_text()
        if not s.strip() or not item.get_visible():
            continue
        assert "." not in s and "|" not in s, (name, s)
        rgb=to_rgb(item.get_color())
        assert np.allclose(rgb, (0,0,0)) or np.allclose(rgb, (1,1,1)), (name,s,rgb)
        fp=font_manager.findfont(item.get_fontproperties(), fallback_to_default=False)
        assert Path(fp).name.lower().startswith("times"), (name,s,fp)
        texts.append(s)
    path=FIGDIR/(name+".pdf")
    fig.savefig(path, bbox_inches="tight", pad_inches=.035)
    fig.savefig(PREVIEW/(name+".png"), dpi=180, bbox_inches="tight", pad_inches=.035)
    data.to_csv(SOURCEDIR/(name+".csv"), index=False)
    MANIFEST.append({"name":name,"type":"geographic_map","caption":caption,"description":description,
                     "sources":["data/visual/*.geojson",str((SOURCEDIR/(name+".csv")).relative_to(ROOT))],
                     "sha256":sha256(path),"projection":"EPSG:5070 NAD83 Conus Albers",
                     "texts":texts,"font":"Times New Roman","text_colors":["black","white"]})
    plt.close(fig)
    print("GEOGRAPHIC FIGURE",name,"source rows",len(data),flush=True)


def calendar_map():
    z=pd.read_csv(ROOT/"data/processed/spot_series.csv",parse_dates=["date"])
    z=z[z.location.isin(MARKETS)&z.date.dt.year.between(2020,2025)].copy()
    z["year"]=z.date.dt.year; z["month"]=z.date.dt.month
    source=z.groupby(["location","year","month"],observed=True).agg(mean_spot=("s","mean"),quotes=("s","count")).reset_index()
    full=pd.MultiIndex.from_product([MARKETS,range(2020,2026),range(1,13)],names=["location","year","month"])
    source=source.set_index(["location","year","month"]).reindex(full).reset_index()
    assert len(source)==432 and not source.duplicated(["location","year","month"]).any()
    vmax=float(np.ceil(source.mean_spot.max()/10)*10)
    norm=PowerNorm(.6,vmin=0,vmax=vmax)
    fig,ax=plt.subplots(figsize=(7.4,8.3));fig.subplots_adjust(left=.025,right=.975,bottom=.11,top=.995)
    basemap(ax,extent=(-97.7,30.5,-80.3,48.8),detail=True)
    radius=175000; inner=48000; width=(radius-inner)/6
    for market in MARKETS:
        b=leader(ax,market,radius,font=10)
        block=source[source.location.eq(market)]
        for row in block.itertuples():
            r=inner+(row.year-2019)*width
            start=90-row.month*30; end=start+30
            color="white" if pd.isna(row.mean_spot) else CMAP(norm(row.mean_spot))
            ax.add_patch(Wedge(b,r,start,end,width=width*.96,fc=color,ec="white",lw=.27,zorder=10))
        ax.add_patch(Circle(b,inner-1500,fc="white",ec="none",zorder=12))
    for text,lon,lat,rot in [("Mississippi",-90.2,42.5,78),("Ohio",-86.0,38.2,10)]:
        ax.text(*xy(lon,lat),text,rotation=rot,fontsize=9,fontstyle="italic",path_effects=HALO,zorder=5)
    b=xy(-94.4,32.1); rr=100000
    for j in range(6):
        ax.add_patch(Wedge(b,34000+j*11500,0,360,width=10000,fc="#e0e3e0",ec="white",lw=.4,zorder=12))
    for a,t in [(90,"Jan"),(0,"Apr"),(-90,"Jul"),(180,"Oct")]:
        d=np.array([np.cos(np.deg2rad(a)),np.sin(np.deg2rad(a))])
        ax.text(*(b+d*rr*1.12),t,ha="center",va="center",fontsize=8,zorder=13)
    ax.annotate("2020",xy=b+np.array([25000,20000]),xytext=b+np.array([150000,65000]),
                fontsize=8,arrowprops={"arrowstyle":"-","color":"black","lw":.45},zorder=20)
    ax.annotate("2025",xy=b+np.array([65000,-60000]),xytext=b+np.array([150000,-65000]),
                fontsize=8,arrowprops={"arrowstyle":"-","color":"black","lw":.45},zorder=20)
    ax.legend(handles=[Patch(fc="white",ec="#c5cbc7",label="No quote")],loc="lower right",frameon=False,fontsize=8)
    north(ax,location=(.69,.91));scale(ax,400,location=(.69,.07))
    locator(ax)
    ticks=sorted(set([0,10,25,50,100,int(vmax)]))
    ticks=[v for v in ticks if v<=vmax]
    colorbar(fig,CMAP,norm,[.20,.066,.60,.014],"Spot freight USD per short ton",ticks)
    save(fig,"17_market_calendar_map","Geographic calendars of monthly grain freight quotations.",source,
         "Six rings run from 2020 inside to 2025 outside; twelve clockwise sectors run January to December. Color is monthly mean spot quotation; exponent 0.6 normalization retains low-value detail. White cells are unavailable quotations. Market anchors are representative locations within USDA quotation regions, not individual terminals. Leaders connect displaced glyphs to these anchors.")


def seasonal_map():
    z=pd.read_csv(ROOT/"data/processed/flow_series.csv",parse_dates=["date"])
    branches=["miss","ohio","ark"]
    cols=[f"{b}_{c}" for b in branches for c in ["up_empty","down_grain_loaded"]]
    z=z[z.date.dt.year.between(2020,2025)].dropna(subset=cols).copy()
    assert z[cols].ge(0).all().all()
    seasons={12:0,1:0,2:0,3:1,4:1,5:1,6:2,7:2,8:2,9:3,10:3,11:3}
    z["season"]=z.date.dt.month.map(seasons)
    nid=json.loads((VISUAL/"nid_selected_locks.json").read_text())
    sites={f["attributes"]["NIDID"]:f["attributes"] for f in nid["features"]}
    coordinate=json.loads((VISUAL/"locks27_coordinate.json").read_text())
    lock27=Transformer.from_crs(coordinate["source_crs"],4326,always_xy=True).transform(coordinate["easting"],coordinate["northing"])
    assert np.allclose(lock27,[coordinate["longitude"],coordinate["latitude"]],rtol=0,atol=1e-9)
    locks={"miss":lock27,
           "ohio":(sites["IL50745"]["LONGITUDE"],sites["IL50745"]["LATITUDE"]),
           "ark":(sites["AR00161"]["LONGITUDE"],sites["AR00161"]["LATITUDE"])}
    displaced={"miss":(-92.6,39.2),"ohio":(-86.8,37.5),"ark":(-93.0,33.9)}
    labels={"miss":"Locks 27","ohio":"Olmsted","ark":"Norrell"}
    rows=[]
    for season,block in z.groupby("season"):
        for b in branches:
            up=float(block[b+"_up_empty"].mean());down=float(block[b+"_down_grain_loaded"].mean())
            rows.append({"season":int(season),"branch":b,"up_empty":up,"down_grain":down,"combined":up+down,
                         "common_weeks":len(block),"longitude":locks[b][0],"latitude":locks[b][1]})
    data=pd.DataFrame(rows);maximum=float(np.ceil(data.combined.max()/100)*100);radius=110000
    fig,axes=plt.subplots(2,2,figsize=(7.4,8.1));fig.subplots_adjust(left=.025,right=.975,bottom=.17,top=.99,wspace=.035,hspace=.07)
    for i,ax in enumerate(axes.flat):
        basemap(ax,extent=(-95.5,31.9,-84.8,41.2))
        for row in data[data.season.eq(i)].itertuples():
            a=xy(*locks[row.branch]); b=xy(*displaced[row.branch]);rr=radius*np.sqrt(row.combined/maximum)
            ax.plot([a[0],b[0]],[a[1],b[1]],color="black",lw=.55,zorder=5)
            ax.scatter(*a,s=9,c="black",ec="white",lw=.35,zorder=6)
            end=90+360*row.up_empty/row.combined
            ax.add_patch(Wedge(b,rr,90,end,fc=C[0],ec="white",lw=.65,zorder=10))
            ax.add_patch(Wedge(b,rr,end,450,fc=C[6],ec="white",lw=.65,zorder=10))
            ax.text(b[0],b[1]-rr-22000,labels[row.branch],ha="center",va="top",fontsize=9.8,path_effects=HALO,zorder=12)
        ax.text(.035,.97,chr(65+i)+"  "+["Winter","Spring","Summer","Autumn"][i],
                transform=ax.transAxes,va="top",fontweight="bold",fontsize=10,zorder=20)
        scale(ax,200,location=(.10,.08),fontsize=7)
        if i==0:north(ax,fontsize=8)
    fig.legend(handles=[Patch(fc=C[0],label="Upbound empty"),Patch(fc=C[6],label="Downbound grain")],
               loc="lower center",bbox_to_anchor=(.5,.12),ncol=2,frameon=False,fontsize=10)
    sizelegend(fig,axes[0,0],[.25,.01,.50,.08],[100,300,600],radius,maximum,"Weekly crossings")
    save(fig,"18_seasonal_crossing_maps","Seasonal geography of empty returns and grain-loaded crossings.",data,
         "All panels use 2020–2025 common complete weeks and identical projection and scale. Circle area is the combined mean weekly upbound-empty and downbound-grain crossing count; sectors show their composition. Each lock remains a separate observation point. Winter is December–February. Locks 27 uses the official USACE NAD83 UTM15 coordinate converted to WGS84; Olmsted and Norrell use the USACE National Inventory of Dams.")


def price_maps(test):
    z=test[test.horizon.eq(1)&test.date.dt.year.isin([2022,2026])&test.date.dt.month.le(10)].copy()
    z["year"]=z.date.dt.year
    data=z.groupby(["year","location"]).agg(n=("excess","size"),median=("excess","median"),
          p10=("excess",lambda a:a.quantile(.1)),p90=("excess",lambda a:a.quantile(.9))).reset_index()
    data["spread"]=data.p90-data.p10
    assert len(data)==12 and data.spread.gt(0).all()
    maximum=float(np.ceil(data.spread.max()/10)*10);radius=145000
    lim=float(np.ceil(data["median"].abs().max()));norm=TwoSlopeNorm(vmin=-lim,vcenter=0,vmax=lim)
    fig,axes=plt.subplots(1,2,figsize=(7.4,5.6));fig.subplots_adjust(left=.025,right=.975,bottom=.19,top=.985,wspace=.035)
    for i,(ax,year) in enumerate(zip(axes,[2022,2026])):
        basemap(ax,extent=(-97.7,32.6,-80.3,47.2))
        for row in data[data.year.eq(year)].itertuples():
            rr=radius*np.sqrt(row.spread/maximum);b=leader(ax,row.location,rr,font=9)
            ax.add_patch(Circle(b,rr,fc=DIV(norm(row.median)),ec="black",lw=.5,zorder=10))
        ax.text(.025,.975,chr(65+i)+"  "+str(year),transform=ax.transAxes,va="top",fontweight="bold",fontsize=10)
        scale(ax,400,location=(.12,.06),fontsize=7)
        if i==0:north(ax,fontsize=8)
    colorbar(fig,DIV,norm,[.10,.105,.34,.014],"Median delivery premium USD per short ton",[-lim,0,lim])
    sizelegend(fig,axes[0],[.56,.01,.41,.15],[10,30,50],radius,maximum,"Central 80 percent spread USD per short ton")
    save(fig,"19_delivery_premium_maps","Geographic contrasts in delivery-premium centers and dispersion.",data,
         "Both panels use one-month test quotes dated January–October in the stated year. Premium equals the delivery-month mean spot quotation minus the current forward quotation in USD per short ton. Fill shows the median; circle area is P90 minus P10. Regional anchors and displaced symbols are identical across years; no spatial interpolation is used.")


def procurement_maps(test):
    rows=[]
    for (h,m),z in test.groupby(["horizon","location"]):
        premium=z.excess.to_numpy();positive=np.maximum(premium,0)
        rows.append({"horizon":int(h),"location":m,"n":len(z),
                     "advance_lower_percent":100*float((premium>0).mean()),
                     "upper_tail_premium":cvar(positive,.9),"mean_positive_premium":float(positive.mean())})
    data=pd.DataFrame(rows);assert len(data)==12
    maximum=float(np.ceil(data.upper_tail_premium.max()/10)*10);radius=145000
    norm=Normalize(vmin=40,vmax=70)
    assert data.advance_lower_percent.between(40,70).all()
    fig,axes=plt.subplots(1,2,figsize=(7.4,5.6));fig.subplots_adjust(left=.025,right=.975,bottom=.19,top=.985,wspace=.035)
    for i,(ax,h) in enumerate(zip(axes,[1,3])):
        basemap(ax,extent=(-97.7,32.6,-80.3,47.2))
        for row in data[data.horizon.eq(h)].itertuples():
            rr=radius*np.sqrt(row.upper_tail_premium/maximum);b=leader(ax,row.location,rr,font=9)
            ax.add_patch(Circle(b,rr,fc=CMAP(norm(row.advance_lower_percent)),ec="black",lw=.5,zorder=10))
        ax.text(.005,1.016,chr(65+i)+"  "+("1 month" if h==1 else "3 months"),transform=ax.transAxes,va="bottom",fontweight="bold",fontsize=10)
        scale(ax,400,location=(.12,.06),fontsize=7)
        if i==0:north(ax,fontsize=8)
    colorbar(fig,CMAP,norm,[.10,.105,.34,.014],"Forward quote cheaper (%)",[40,50,60,70])
    sizelegend(fig,axes[0],[.56,.01,.41,.15],[10,25,40],radius,maximum,"Upper tail premium (USD per short ton)")
    save(fig,"20_advance_purchase_geography","Geography of advance-quotation advantages and unreserved freight exposure.",data,
         "All 3408 distinct test quote opportunities are used once. Color gives the percentage with a strictly cheaper forward quote than the subsequent delivery-month mean spot quote. Circle area is the empirical upper-tail mean of the positive delivery premium, with alpha 0.9 and fractional boundary weighting. This is a retrospective comparison of quotations, independent of fitted-model choices.")


def main():
    test=pd.read_parquet(ROOT/"outputs/tables/predictions_v2.parquet")
    test=test[test["split"].eq("test")].copy()
    for _,g in test.groupby("row_id"):
        assert g[["forward","target","location","horizon"]].nunique().eq(1).all()
    test=test.drop_duplicates("row_id").copy();test["date"]=pd.to_datetime(test.date)
    assert len(test)==3408 and test.groupby("horizon").size().to_dict()=={1:1690,3:1718}
    assert set(test.location)==set(MARKETS)
    test["excess"]=test.target-test.forward
    anchors=pd.DataFrame([{"market":m,"longitude":ANCHORS[m][0],"latitude":ANCHORS[m][1],
                "glyph_longitude":GLYPHS[m][0],"glyph_latitude":GLYPHS[m][1],
                "coordinate_role":"cartographic anchor within USDA quotation region"} for m in MARKETS])
    anchors.to_csv(SOURCEDIR/"geographic_market_anchors.csv",index=False)
    lon,lat=INV.transform(*xy(-90,40));assert abs(lon+90)<1e-8 and abs(lat-40)<1e-8
    assert np.isclose(cvar([0,0,10],.5),20/3)
    seasonal_map();price_maps(test);procurement_maps(test)
    path=ROOT/"outputs/tables/geographic_figure_manifest.json"
    path.write_text(json.dumps(MANIFEST,ensure_ascii=False,indent=2),encoding="utf-8")
    print("GEOGRAPHIC AUDIT PASS: three retained PDF figures, original test cohort, projected geometry, font and text checks",flush=True)


if __name__=="__main__":
    main()
