"""사진별 우연 상관 수준(null)과 반사 색(chroma).

null: OS 패턴을 홍채 중심 기준으로 회전(45° 간격 7개)·상하/좌우 뒤집기 → 진짜 대응이 없어진 패턴과의 최대 NCC.
      같은 탐색창·같은 겹침 조건·같은 후보 규칙(경계 제외)으로 구한다.
chroma: 반사 패턴(고주파 V 상위 화소)의 (RGB − 배경 RGB) 의 (max−min)/max, 화소 가중 평균.
"""
import sys, json, math, cv2, numpy as np, pandas as pd
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "outputs" / "reflex_improve"
OUT.mkdir(parents=True, exist_ok=True)
from common import parse_labelme
import deviation as dv
cal = dv.load_cal(); cfg = cal["reg"]
HR, v0, gate, K = cal["hirschberg_pd_per_mm"], cal["reflex_v0_pd"], cfg["v_gate_pd"], cal["limbal_pd_per_mm"]
dev = pd.read_csv(ROOT / "data" / "csv" / "deviation.csv", encoding="utf-8-sig").set_index("image_id")
step = cfg["step_mm"]; Kk = int(round(cfg["tmax_mm"] / step))

def transforms(a):
    n = a.shape[0]; c = (n - 1) / 2
    out = []
    for ang in (45, 90, 135, 180, 225, 270, 315):
        M = cv2.getRotationMatrix2D((c, c), ang, 1.0)
        out.append(lambda x, M=M, n=n: cv2.warpAffine(x.astype(np.float32), M, (n, n), flags=cv2.INTER_NEAREST, borderValue=0))
    out.append(lambda x: np.ascontiguousarray(x[::-1, :]))
    out.append(lambda x: np.ascontiguousarray(x[:, ::-1]))
    return out

def peak_of(C):
    best = -1.0
    for tx, ty, c, edge in dv._candidates(C, step, Kk):
        if not edge:
            return c
    return best

def chroma(img, e, Rm):
    (c, r) = e["iris"]; ppm = 2 * r / dv.HVID_MM
    g = np.arange(-cfg["half_mm"], cfg["half_mm"] + 1e-9, step); U, V = np.meshgrid(g, g)
    pts = np.asarray(c)[None, None, :] + ppm * (U[..., None] * Rm[0] + V[..., None] * Rm[1])
    bgr = cv2.remap(img, pts[..., 0].astype(np.float32), pts[..., 1].astype(np.float32), cv2.INTER_LINEAR).astype(np.float32)
    s, valid = dv._sample_cornea(img.max(axis=2), e, Rm, cfg, cfg["bg_mm"][0])
    if valid.sum() < 50 or s[valid].max() <= 0:
        return np.nan
    k = 2 * int(round(cfg["bg_mm"][0] / step)) + 1
    bg = np.stack([cv2.medianBlur(np.clip(np.where(valid, bgr[..., i], np.median(bgr[..., i][valid])), 0, 255).astype(np.uint8), k)
                   .astype(np.float32) for i in range(3)], -1)
    thr = np.quantile(s[valid], 0.95)
    m = valid & (s >= max(thr, 1e-3))
    d = np.clip(bgr[m] - bg[m], 0, None)
    w = d.max(axis=1)
    ch = (d.max(axis=1) - d.min(axis=1)) / np.maximum(w, 1e-6)
    return float((ch * w).sum() / max(w.sum(), 1e-6))

rows = []
for iid, r in dev.iterrows():
    js = json.load(open(ROOT / "data" / "labelme" / f"{iid}.json", encoding="utf-8"))
    img = cv2.imread(str(ROOT / "data" / "images" / f"{iid}.jpg"))
    E = parse_labelme(js)["eyes"]; Rm = dv.face_frame(E)
    gray = img.max(axis=2)
    pats = []
    for bg in cfg["bg_mm"]:
        s1, m1 = dv._sample_cornea(gray, E["OD"], Rm, cfg, bg); s2, m2 = dv._sample_cornea(gray, E["OS"], Rm, cfg, bg)
        pats.append((s1, m1, s2, m2))
    C = np.mean(np.stack([dv._ncc_map(*p, Kk) for p in pats]), axis=0)
    true_pk = peak_of(C)
    nulls = []
    for T in transforms(pats[0][2]):
        Cn = np.mean(np.stack([dv._ncc_map(s1, m1, T(s2), T(m2.astype(np.float32)) > 0.5, Kk) for s1, m1, s2, m2 in pats]), axis=0)
        nulls.append(peak_of(Cn))
    nulls = np.array(nulls)
    rows.append(dict(image_id=iid, gl=int(bool(r.glasses) or bool(r.trial_frame)), ncc_ok=int(r.reg_ok),
                     why=r.reg_reason if isinstance(r.reg_reason, str) else "", peak=round(true_pk, 3), margin=r.reg_margin,
                     null_max=round(nulls.max(), 3), null_med=round(float(np.median(nulls)), 3),
                     rank=int((nulls >= true_pk).sum()),
                     R=round(-HR * r.reg_tx_mm - cal["reflex_h0_pd"], 1),
                     chroma_OD=round(chroma(img, E["OD"], Rm), 3), chroma_OS=round(chroma(img, E["OS"], Rm), 3)))
df = pd.DataFrame(rows)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 100)
print(df.to_string())
df.to_csv(OUT / "null_and_color.csv", index=False, encoding="utf-8-sig")
