"""Rebuild the five retained data plots and compare their numeric source rows."""
from common import ROOT, np
import importlib
import pandas as pd

fig=importlib.import_module("07_figures")
import matplotlib as mpl
# Restore the base style between the two historical plotting modules.
plot_style=mpl.rcParams.copy()
mpl.rcdefaults()
geo=importlib.import_module("12_geographic_figures")
map_style=mpl.rcParams.copy()
mpl.rcParams.update(plot_style)
out=ROOT/"revision/figures"
out.mkdir(exist_ok=True)
for mod in (fig,geo):
    mod.FIGDIR=out
    mod.SOURCEDIR=out
p=pd.read_parquet(ROOT/"outputs/tables/predictions_v2.parquet").query("split=='test'").copy()
p["cost"]=np.where(p.pred_spot>p.forward,p.forward,p.target)
flow=pd.read_csv(ROOT/"data/processed/flow_series.csv",parse_dates=["date"]).set_index("date")
fig.directional_ribbons(flow)
with mpl.rc_context(map_style):
    geo.seasonal_map()
fig.return_hexbins(p,pd.read_parquet(ROOT/"data/processed/panel_lag5.parquet"))
x=p.drop_duplicates("row_id").copy()
x["excess"]=x.target-x.forward
with mpl.rc_context(map_style):
    geo.procurement_maps(x)
fig.policy_ecdfs(p)
for f in (ROOT/"outputs/figures/source_data").glob("*.csv"):
    if f.name[:2] in {"02","05","09","18","20"}:
        pd.testing.assert_frame_equal(pd.read_csv(f),pd.read_csv(out/f.name),rtol=0,atol=1e-10)
for num in ("02","05","09","18","20"):
    assert len(list(out.glob(num+"_*.pdf")))==1
print("Five retained plots checked.")
