"""Freeze small public-domain cartographic inputs without changing the research data."""
from common import *
from datetime import datetime, timezone
import requests
from shapely.geometry import shape, mapping, box

def main():
    folder=ROOT/"data/visual"
    folder.mkdir(exist_ok=True)
    manifest=folder/"manifest.json"
    if manifest.exists():
        for row in json.loads(manifest.read_text(encoding="utf-8")):
            assert sha256(folder/row["file"])==row["sha256"]
        print("VISUAL INPUTS frozen hashes verified",flush=True)
        return
    (ROOT/"work").mkdir(exist_ok=True)
    extent=box(-98,27,-78,49)
    rows=[]
    for name in ["ne_10m_rivers_lake_centerlines", "ne_50m_admin_0_countries", "ne_50m_admin_1_states_provinces_lines"]:
        url=f"https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/{name}.geojson"
        response=requests.get(url,timeout=90);response.raise_for_status()
        raw=response.content
        (ROOT/f"work/{name}.geojson").write_bytes(raw)
        features=[]
        for feature in response.json()["features"]:
            geom=shape(feature["geometry"])
            if not geom.intersects(extent):continue
            clipped=geom.intersection(extent)
            features.append({"type":"Feature","properties":feature["properties"],"geometry":mapping(clipped)})
        assert features
        filename=name+"_study_extent.geojson"
        (folder/filename).write_text(json.dumps({"type":"FeatureCollection","features":features},separators=(",",":")),encoding="utf-8")
        rows.append({"file":filename,"sha256":sha256(folder/filename),"url":url,
                     "download_sha256":hashlib.sha256(raw).hexdigest(),"features":len(features),
                     "license":"Natural Earth public domain","license_url":"https://www.naturalearthdata.com/about/terms-of-use/",
                     "operation":"Geometric clipping only to longitude -98 to -78 and latitude 27 to 49",
                     "retrieved_utc":datetime.now(timezone.utc).isoformat()})
        print("VISUAL INPUT",filename,len(features),(folder/filename).stat().st_size,flush=True)
    colors=json.loads((folder/"palette.json").read_text(encoding="utf-8"))["colors"]
    assert len(set(colors))==10
    rows.append({"file":"palette.json","sha256":sha256(folder/"palette.json"),"source":"Fixed RGB swatches used in the figures"})
    manifest.write_text(json.dumps(rows,indent=2),encoding="utf-8")
    print("PALETTE",colors,flush=True)

if __name__=="__main__":main()
