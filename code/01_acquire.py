"""Download immutable public snapshots and their metadata. Run from this project."""
from common import *
from datetime import datetime, timezone
import time, requests, pandas as pd

SOURCES = {
    "deqi-uken": "Primary market spot quotes",
    "svms-9yya": "One-month forward indications, explicit delivery month",
    "uuhv-5etw": "Three-month forward indications, explicit delivery month",
    "w6ip-grsn": "Directional empty and loaded barge counts",
    "n4pw-9ygw": "Grain tonnage by lock and commodity",
    "x88w-atzp": "US diesel price, public EIA series via USDA",
}
def main():
    session = requests.Session()
    session.headers["User-Agent"] = "TRE-open-barge-research/1.0"
    manifest_path = ROOT / "data/manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else []
    known = {m["file"]:m for m in manifest}
    def get_save(name, url, params=None):
        path = ROOT / "data/raw" / name
        if path.exists():
            if name not in known or sha256(path) != known[name]["sha256"]:
                raise ValueError(f"Untracked or changed raw file: {name}")
            return path
        for attempt in range(3):
            try:
                response = session.get(url, params=params, timeout=90)
                response.raise_for_status()
                if response.headers.get("Content-Type", "").startswith("text/html"):
                    raise ValueError("Unexpected HTML in data response")
                break
            except (requests.RequestException, ValueError):
                if attempt == 2:
                    raise
                time.sleep(2 ** attempt)
        partial = path.with_suffix(path.suffix + ".partial")
        partial.write_bytes(response.content)
        partial.replace(path)
        record = {"file":name, "url":response.url, "retrieved_utc":datetime.now(timezone.utc).isoformat(),
                  "bytes":path.stat().st_size, "sha256":sha256(path), "status":response.status_code}
        manifest.append(record); known[name] = record
        save_json("data/manifest.json", manifest)
        print("DOWNLOADED", name, path.stat().st_size, flush=True)
        return path
    for ident in SOURCES:
        get_save(ident+"_metadata.json", f"https://agtransport.usda.gov/api/views/{ident}.json")
        where = "date >= '2004-01-01T00:00:00' AND date < '2026-12-13T00:00:00'"
        if ident == "x88w-atzp":
            where += " AND region = 'US'"
        p = get_save(ident+".csv", f"https://agtransport.usda.gov/resource/{ident}.csv",
                    {"$where":where, "$order":"date", "$limit":100000})
        d = pd.read_csv(p)
        assert 0 < len(d) < 100000, "Pagination needed; do not silently truncate."
        assert "date" in d and d.date.notna().all()
    get_save("usgs_daily.json", "https://waterservices.usgs.gov/nwis/dv/",
             {"format":"json","sites":"07032000,07010000","startDT":"2004-01-01",
              "endDT":"2026-12-08","parameterCd":"00060,00065","siteStatus":"all"})
    note = "# Data manifest\n\nAll files are immutable, publicly accessible downloads. Exact URLs, hashes and retrieval times are in manifest.json.\n\n"
    note += "\n".join(f"- {k}: {v}; official USDA Open Ag Transport. Dataset metadata and missing cells are retained." for k,v in SOURCES.items())
    note += "\n- USGS: daily discharge/height for Memphis 07032000 and St. Louis 07010000, when the returned official series exists. No invented replacement values.\n\nQuotes are market indications, not transaction confirmations. Counts are crossing events, not identified unique fleet assets. Data are latest historical revisions, not first-release vintages. USDA GTR says its tables aggregate non-confidential, non-copyrighted sources; public USGS government data are reused with attribution.\n"
    (ROOT/"data/manifest.md").write_text(note, encoding="utf-8")
    save_json("outputs/tables/download_summary.json", {m["file"]:m["bytes"] for m in manifest})
if __name__ == "__main__":
    main()

