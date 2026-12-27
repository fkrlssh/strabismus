"""학습용 합성 편위 표본 (README §16.2): 사진의 한 눈(20%는 두 눈을 같은 방향 = 시선 이동)을 무작위 각도로 돌린
눈 ROI 와 target. 크게 돌아간 눈(눈구석·눈꺼풀에 가린 홍채)이 실제 학습 데이터에 거의 없어서 만든다.

- phantom_check.synth_rotation 을 쓰되, 팬텀의 생성 설정과 겹치지 않게 고른다(팬텀 점수가 생성기를 외워 부풀지 않게):
  눈 메우기 NS(팬텀 TELEA), 눈꺼풀 띠 0.3–0.4·0.6–0.7mm(팬텀 0.5), 내안각 이동 경사 시작 0.5–0.7·0.9–1.1mm /
  끝 1.5–1.8·2.2–2.5mm(팬텀 0.8/2.0), 물리 상수는 균등분포(팬텀 정규분포), 각도는 5–40Δ 연속값(팬텀 12·20·30Δ).
  반사 층 분리와 합성 섞기는 같으므로, 합성 학습 모델의 팬텀 점수는 상한으로만 본다(채택은 실제 사진으로 판단).
- target 은 사진과 '같은 변형장'으로 원래 홍채 원판을 옮겨 만든다(내안각 근처는 덜 움직이고, 눈꺼풀 띠는 그대로).
- train_periseg.py --synth-dir 는 학습 fold 환자 표본만 읽는다.

  python scripts/synth_bank.py --n 20 --workers 16      → data/synth_bank/ (환자 사진 파생물: 저장소에 올리지 않음)
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import zlib
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA_DIR, IMG_DIR, LABELME_DIR, imread, imwrite  # noqa: E402
import deviation as dv  # noqa: E402
from phantom_check import synth_rotation  # noqa: E402
from train_periseg import eye_roi, usable_eyes  # noqa: E402

OUT = DATA_DIR / "synth_bank"


def _two_ranges(rng, a, b):
    """두 구간 a=(lo,hi), b=(lo,hi) 중 하나에서 균등하게."""
    lo, hi = a if rng.random() < 0.5 else b
    return float(rng.uniform(lo, hi))


def _warp_map(m, warp):
    """synth_rotation 이 사진에 준 변형을 같은 크기의 float 지도 m 에도 적용."""
    x0, y0, mx, my, blend = warp
    h, w = mx.shape
    sub = m[y0:y0 + h, x0:x0 + w]
    moved = cv2.remap(sub, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    out = m.copy()
    out[y0:y0 + h, x0:x0 + w] = blend * moved + (1 - blend) * sub
    return out


def make(job):
    iid, n = job
    cv2.setNumThreads(1)
    js = json.load(open(LABELME_DIR / f"{iid}.json", encoding="utf-8"))
    img = imread(IMG_DIR / f"{iid}.jpg")
    S = {s["label"]: s for s in js["shapes"]}
    rows = []
    for eye in usable_eyes(js):
        need = [f"eye_{eye}", f"iris_{eye}", f"medial_canthus_{eye}", f"lateral_canthus_{eye}"]
        if not all(k in S for k in need):
            continue
        poly = np.array(S[f"eye_{eye}"]["points"], np.float64)
        (cx, cy), (ex, _) = np.array(S[f"iris_{eye}"]["points"])
        med = np.array(S[f"medial_canthus_{eye}"]["points"][0])
        lat = np.array(S[f"lateral_canthus_{eye}"]["points"][0])
        eye_full = np.zeros(img.shape[:2], np.uint8)
        cv2.fillPoly(eye_full, [np.round(poly * 16).astype(np.int32)], 1, shift=4)
        disk0 = np.zeros(img.shape[:2], np.float32)       # 가린 부분까지 포함한 원래 홍채 원판
        cv2.circle(disk0, (int(round(cx * 16)), int(round(cy * 16))), int(round(abs(ex - cx) * 16)), 1.0, -1, shift=4)
        for k in range(n):
            rng = np.random.default_rng(zlib.crc32(f"{iid}_{eye}_{k}".encode()))
            mode = "version" if rng.random() < 0.2 else "single"
            axis = "h" if rng.random() < 0.7 else "v"
            dpd = float(rng.choice([-1.0, 1.0]) * rng.uniform(5, 40))
            hr = float(rng.uniform(16, 24))
            li = float(rng.uniform(9, 11))
            kw = dict(inpaint=cv2.INPAINT_NS, er_mm=_two_ranges(rng, (0.3, 0.4), (0.6, 0.7)),
                      ramp=(_two_ranges(rng, (0.5, 0.7), (0.9, 1.1)), _two_ranges(rng, (1.5, 1.8), (2.2, 2.5))))
            sgn = ({"OD": 1, "OS": -1} if axis == "h" else {"OD": 1, "OS": 1}) if mode == "version" else {eye: 1}
            try:
                sim, disk = img, disk0
                for sd in sgn:
                    sim, _, _, warp = synth_rotation(sim, js, sd, axis, sgn[sd] * dpd, dv.DEFAULT_CAL, li, li - 100.0 / hr,
                                                     return_warp=True, **kw)
                    disk = _warp_map(disk, warp)
            except Exception as ex:  # noqa: BLE001  (라벨이 모자란 사진 등은 건너뜀)
                print(f"[skip] {iid} {eye} {k}: {ex}", flush=True)
                continue
            crop, (x0, y0) = eye_roi(sim, poly, med, lat)
            h, w = crop.shape[:2]
            e = eye_full[y0:y0 + h, x0:x0 + w] > 0
            tgt = e.astype(np.uint8)
            tgt[e & (disk[y0:y0 + h, x0:x0 + w] > 0.5)] = 2
            name = f"{iid}_{eye}_{k:02d}"
            imwrite(OUT / f"{name}.png", crop)
            imwrite(OUT / f"{name}_t.png", tgt)
            rows.append(dict(sample=name, image_id=iid, eye=eye, mode=mode, axis=axis, dpd=round(dpd, 1),
                             iris_px=int((tgt == 2).sum())))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=20, help="눈마다 합성 표본 수")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    shutil.rmtree(OUT, ignore_errors=True)
    OUT.mkdir(parents=True)
    ids = sorted(p.stem for p in LABELME_DIR.glob("*.json"))
    with Pool(args.workers) as pool:
        rows = [r for rs in pool.imap_unordered(make, [(i, args.n) for i in ids]) for r in rs]
    df = pd.DataFrame(rows).sort_values("sample")
    df.to_csv(OUT / "bank.csv", index=False)
    print(f"{len(df)} 표본 ({df.image_id.nunique()}장): mode {df['mode'].value_counts().to_dict()}, axis {df.axis.value_counts().to_dict()}")
    assert (df.iris_px > 0).mean() > 0.95, "홍채가 안 보이는 합성 표본이 너무 많음"


if __name__ == "__main__":
    main()
