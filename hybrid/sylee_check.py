"""sylee 배포용 가중치(periseg_synth_foldall_s0·1·2, 우리 53장 전부로 학습) 동작 확인.

⚠ 53장 모두 이 모델의 학습에 들어갔다 → 아래 오차는 '돌아가는지' 확인용이고 성능 비교가 아니다(답을 본 모델).
공정한 비교에는 환자를 뺀 fold 모델(periseg_synth_fold0–3_s0–2)이 필요하다.

같은 사진에 빠른 자동 라벨을 두 번 만든다: SAM ViT-B(우리 데모와 같음) / periseg 시드 3개 앙상블(sylee 채택 설정).
데이터셋 라벨(data/labelme)과 홍채 중심·내안각 차이를 잰다. → work/sylee_check.csv
"""
from __future__ import annotations

import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SY = ROOT / "teammates" / "seyoung"     # 세영 코드 사본 (origin/sylee 6cca44b, git 제외)
VS = SY / "scripts"
sys.path.insert(0, str(ROOT / "scripts"))
from common import IMG_DIR, LABELME_DIR, MODEL_PATH, SIDES, imread, load_json, parse_labelme  # noqa: E402
import auto_label as al  # noqa: E402  (우리 것)
import deviation as dv  # noqa: E402


def load_vendor(name, alias):
    spec = importlib.util.spec_from_file_location(alias, VS / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules[alias] = m
    spec.loader.exec_module(m)
    return m


ps = load_vendor("periseg", "periseg")           # sylee periseg (다른 이름과 겹치지 않음)
al_s = load_vendor("auto_label", "auto_label_sylee")


def geom(js):
    E = parse_labelme(js)["eyes"]
    if any(E[s]["eye"] is None or E[s]["iris"] is None for s in SIDES):
        return None
    ppm = dv.binocular_scale(E)
    R = dv.face_frame(E)
    out = {}
    for s in SIDES:
        med, _ = dv._canthi(E[s], s)
        out[s] = dict(c=np.asarray(E[s]["iris"][0], float), med=np.asarray(med, float), r=float(E[s]["iris"][1]))
    return out, ppm, R


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    det = al.FaceDetector(MODEL_PATH)
    sam = al.SamSegmenter(al.SAM_FAST_CKPT)
    t = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    seg = ps.PeriSegmenter([SY / "models" / f"periseg_synth_foldall_s{s}.pth" for s in range(3)])
    t_load = time.perf_counter() - t
    print(f"periseg 적재 {t_load:.1f}s · {seg.name} · {seg.device}")
    rows = []
    for jp in sorted(LABELME_DIR.glob("*.json")):
        iid = jp.stem
        img = imread(IMG_DIR / f"{iid}.jpg")
        ref = geom(load_json(jp))
        for tag, mod, s in (("sam", al, sam), ("periseg", al_s, seg)):
            t = time.perf_counter()
            js, found = mod.label_image(img, det, s, iid, {"glasses": False}, verbose=False, fast_detect=True)
            dt = time.perf_counter() - t
            g = geom(js)
            row = dict(image_id=iid, seg=tag, t_s=dt, ok=g is not None)
            if g and ref:
                (G, _, _), (Rf, ppm, R) = g, ref
                for e in SIDES:
                    row[f"iris_mm_{e}"] = float(np.linalg.norm(G[e]["c"] - Rf[e]["c"]) / ppm)
                    row[f"med_mm_{e}"] = float(np.linalg.norm(G[e]["med"] - Rf[e]["med"]) / ppm)
                    # 판정에 쓰는 수평 성분(홍채 x − 내안각 x)의 차이 → Δ (limbal 9.3Δ/mm)
                    h = R[0] @ ((G[e]["c"] - G[e]["med"]) - (Rf[e]["c"] - Rf[e]["med"])) / ppm
                    row[f"h_pd_{e}"] = float(abs(h) * 9.3)
            rows.append(row)
        print(iid, " | ".join(f"{r['seg']} {r['t_s']:.2f}s iris {r.get('iris_mm_OD', np.nan):.2f}/{r.get('iris_mm_OS', np.nan):.2f}mm"
                               for r in rows[-2:]), flush=True)
    df = pd.DataFrame(rows)
    (HERE / "work").mkdir(exist_ok=True)
    df.to_csv(HERE / "work" / "sylee_check.csv", index=False, encoding="utf-8-sig")
    print(f"\nGPU 최대 메모리 {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")
    for tag, g in df.groupby("seg"):
        iris = pd.concat([g.iris_mm_OD, g.iris_mm_OS]).dropna()
        med = pd.concat([g.med_mm_OD, g.med_mm_OS]).dropna()
        h = pd.concat([g.h_pd_OD, g.h_pd_OS]).dropna()
        print(f"{tag:8s} 라벨 성공 {int(g.ok.sum())}/{len(g)} · 사진당 {g.t_s.iloc[1:].median():.2f}s · "
              f"홍채 중심 중앙값 {iris.median():.2f}mm, 상위10% {iris.quantile(.9):.2f}mm, 1mm 초과 {int((iris > 1).sum())}눈 · "
              f"내안각 1mm 초과 {int((med > 1).sum())}눈 · 수평 성분 중앙값 {h.median():.1f}Δ 상위10% {h.quantile(.9):.1f}Δ")


if __name__ == "__main__":
    main()
