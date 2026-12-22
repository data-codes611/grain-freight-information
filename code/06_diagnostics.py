"""Targeted checks for the strongest simple baseline and fixed time/calendar subsets."""
from common import *
import importlib.util
import pandas as pd
spec=importlib.util.spec_from_file_location("experiments",ROOT/"code/04_experiments.py")
ex=importlib.util.module_from_spec(spec);spec.loader.exec_module(ex)

def main():
    cfg=json.loads((ROOT/"data/processed/features.json").read_text(encoding="utf-8"))
    chosen=json.loads((ROOT/"outputs/tables/chosen_v2.json").read_text(encoding="utf-8"))
    pieces=[]
    for tag,lag,rolling in [("ridge_lag12",12,False),("ridge_lag19",19,False),("ridge_rolling10y",5,True)]:
        d=pd.read_parquet(ROOT/f"data/processed/panel_lag{lag}.parquet")
        d=d[d.location.ne("Lower Ohio")]
        for h in [1,3]:
            for variant in ["base","full"]:
                features=[c for c in cfg[str(lag)][variant] if c!="market_Lower Ohio"]
                p=ex.predict_schedule(d[d.horizon==h],features,"ridge",chosen[f"{h}_ridge"],
                                      "2020-01-01","2026-10-01",rolling=rolling)
                p["family"]="ridge";p["variant"]=variant;p["tag"]=tag;pieces.append(p)
        print("DIAGNOSTIC",tag,flush=True)
    p=pd.concat(pieces,ignore_index=True)
    p.to_parquet(ROOT/"outputs/tables/ridge_robust_predictions_v2.parquet",index=False)
    ex.evaluate(p,"ridge_robust","v2")
    d=pd.read_parquet(ROOT/"outputs/tables/predictions_v2.parquet")
    # No selection: display the fixed full test, the 2022 shock year, and its complement.
    for label,subset in [("excluding_2022",d[d.date.dt.year.ne(2022)]),("year_2022",d[d.date.dt.year.eq(2022)])]:
        # Fixed-policy selection still receives all pre-2020 validation data.
        v=d[d.split.eq("validation")]
        z=pd.concat([subset[subset.split.eq("test")],v],ignore_index=True)
        ex.evaluate(z,label,"v2")
    print("DIAGNOSTICS DONE",flush=True)
if __name__=="__main__":main()

