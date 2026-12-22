"""Independent archived-report checks, price-unit fixtures and source-driven amendment evidence."""
from common import *
import pandas as pd, re
import fitz

def main():
    refs=[
        ("GTR10132022.pdf","2022-10-11",11,[2653,1050,696]),
        ("GTR08212025.pdf","2025-08-19",17,[464,698,562]),
        ("GTR11192026.pdf","2026-11-17",17,[530,528,520])]
    rows=[];man=[]
    for name,date,page,expected in refs:
        path=ROOT/"data/raw/archive_checks"/name
        assert path.exists(),f"Missing archived source: {path}"
        doc=fitz.open(path);text=doc[page-1].get_text()
        assert "St. Louis" in text and re.search(r"Table\s+9\b",text)
        man.append({"file":name,"url":"https://www.ams.usda.gov/sites/default/files/media/"+name,
                    "page":page,"bytes":path.stat().st_size,"sha256":sha256(path)})
        for ident,ref in zip(["deqi-uken","svms-9yya","uuhv-5etw"],expected):
            d=pd.read_csv(ROOT/f"data/raw/{ident}.csv")
            z=d[(d.date.str[:10]==date)&d.location.eq("St. Louis")]
            assert len(z)==1
            value=float(z.rate.iloc[0])
            assert abs(value-ref)<=.501, "Archive mismatch exceeds quote display rounding."
            assert str(ref) in text.replace(",",""),"Expected published value missing from source page."
            rows.append({"file":name,"page":page,"date":date,"dataset":ident,
                         "api_percent_tariff":value,"printed_rounded_percent":ref,"difference":value-ref,
                         "dollar_per_short_ton":value*3.99/100})
    duplicates=[]
    for ident in ["deqi-uken","svms-9yya","uuhv-5etw"]:
        d=pd.read_csv(ROOT/f"data/raw/{ident}.csv")
        p=d.pivot(index="date",columns="location",values="rate")
        paired=p[["Cincinnati","Lower Ohio"]].dropna()
        delta=(paired.Cincinnati-paired["Lower Ohio"]).abs()
        duplicates.append({"dataset":ident,"paired":len(paired),"identical":int(delta.lt(1e-9).sum()),
                           "fraction_identical":float(delta.lt(1e-9).mean()),"max_difference":float(delta.max())})
    pd.DataFrame(rows).to_csv(ROOT/"outputs/tables/archive_quote_checks.csv",index=False)
    save_json("outputs/tables/archive_check_manifest.json",man)
    save_json("outputs/tables/source_amendment_evidence.json",{
        "archived_spot_forward_comparisons":len(rows),"all_within_display_rounding":True,
        "legacy_ohio_overlap":duplicates,
        "tariff_issue":{"dataset_metadata_lower_ohio":4.46,"archived_2022_map_lower_ohio":4.04,
                        "source":"GTR10132022.pdf, p.11","effect":"V1 retained. V2 uses the six assessments in 2025/2026 Table 9, with Cincinnati/Ohio 4.69, excluding the legacy Lower Ohio conversion."},
        "specific_legacy_anomaly":{"date":"2012-02-28","dataset":"svms-9yya",
                                    "Cincinnati":342,"Lower_Ohio":3342,
                                    "status":"not silently corrected; all raw records and v1 outputs retained"}})
    print("SOURCE AUDIT",len(rows),"independent rounded quote checks passed",flush=True)
if __name__=="__main__":main()

