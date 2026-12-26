import sys, json, math, cv2, numpy as np, pandas as pd
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "outputs" / "reflex_improve"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(HERE))
from common import parse_labelme, SIDES
import deviation as dv
import blobmatch as bm
cal = dv.load_cal(); cfg = cal["reg"]
HR, v0, gate, K = cal["hirschberg_pd_per_mm"], cal["reflex_v0_pd"], cfg["v_gate_pd"], cal["limbal_pd_per_mm"]
dev = pd.read_csv(ROOT / "data" / "csv" / "deviation.csv", encoding="utf-8-sig").set_index("image_id")

def ncc_cands(img, E, Rm, v_geo):
    gray = img.max(axis=2); step = cfg["step_mm"]; Kk = int(round(cfg["tmax_mm"] / step))
    maps = []
    for bg in cfg["bg_mm"]:
        s1, m1 = dv._sample_cornea(gray, E["OD"], Rm, cfg, bg); s2, m2 = dv._sample_cornea(gray, E["OS"], Rm, cfg, bg)
        maps.append(dv._ncc_map(s1, m1, s2, m2, Kk))
    C = np.mean(np.stack(maps), axis=0)
    out = []
    for tx, ty, c, edge in dv._candidates(C, step, Kk):
        if edge: continue
        if v_geo is not None and abs(-HR * ty - v0 - v_geo) > gate: continue
        out.append((tx, ty, c))
    return out

rows = []
for iid, r in dev.iterrows():
    js = json.load(open(ROOT / "data" / "labelme" / f"{iid}.json", encoding="utf-8"))
    img = cv2.imread(str(ROOT / "data" / "images" / f"{iid}.jpg"))
    E = parse_labelme(js)["eyes"]; Rm = dv.face_frame(E)
    gl = bool(r.glasses) or bool(r.trial_frame)
    v_ok = bool(r.OD_v_constrained) and bool(r.OS_v_constrained)
    v_geo = K * (r.OD_iris_y_up_mm - r.OS_iris_y_up_mm) if v_ok else None
    ppm = dv.binocular_scale(E)
    b1, m1, _ = bm.detect(img, E["OD"], Rm, gl); b2, m2, _ = bm.detect(img, E["OS"], Rm, gl)
    cands = ncc_cands(img, E, Rm, v_geo)
    sup = [bm.support(b1, m1, b2, m2, ppm, (tx, ty)) for tx, ty, c in cands[:3]]
    row = dict(image_id=iid, gl=int(gl), ncc_ok=int(r.reg_ok), why=r.reg_reason if isinstance(r.reg_reason, str) else "",
               n1=len(b1), n2=len(b2))
    for i, ((tx, ty, c), s) in enumerate(zip(cands[:3], sup)):
        row[f"c{i}"] = f"R{-HR*tx-cal['reflex_h0_pd']:+.0f} ncc{c:.2f} k{s['k']}/{s['m1']} nfa{s['nfa']:.1e}"
    rows.append(row)
df = pd.DataFrame(rows)
pd.set_option("display.width", 300); pd.set_option("display.max_rows", 100); pd.set_option("display.max_colwidth", 40)
print(df.to_string())
df.to_csv(OUT / "point_support.csv", index=False, encoding="utf-8-sig")
