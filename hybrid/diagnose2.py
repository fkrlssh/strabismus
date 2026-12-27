"""진단 2: 팬텀 자동 경로(기존 SAM)에서 놓친 사진은 무엇이 틀렸나 — 안쪽 눈구석 / 척도(홍채 반지름) / 홍채 중심 / 반사.
정답 = 바탕 사진 라벨 (합성은 홍채·반사만 옮기고 눈구석·눈꺼풀은 그대로 둔다)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))
from common import IMG_DIR, LABELME_DIR, SIDES, imread, load_json, parse_labelme  # noqa: E402
import deviation as dv  # noqa: E402
import phantom_check as pc  # noqa: E402

WORK = HERE / "work"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    base = json.loads(json.dumps(dv.DEFAULT_CAL))
    raw_b = dv.raw_all(base)
    cals = {pid: dv.calibrate(raw_b[raw_b["patient_id"] != pid], base, verbose_notes=False) for pid in pc.BASE_PICK}
    meta = {m["name"]: m for m in json.loads((WORK / "phantom_meta.json").read_text(encoding="utf-8"))}
    ph = pd.read_csv(WORK / "phantom_rows.csv")
    ph = ph[(ph.path == "base") & (ph["mode"] == "fixed")]
    rows = []
    for r in ph.itertuples():
        mm = meta[r.name]
        js = load_json(LABELME_DIR / f"{mm['image_id']}.json")
        img = imread(IMG_DIR / f"{mm['image_id']}.jpg")
        cal = cals[mm["patient_id"]]
        _, s_i, _ = pc.synth_rotation(img, js, mm["side"], "h", mm["dpd"], cal)
        E0, Ef = parse_labelme(js)["eyes"], parse_labelme(load_json(pc.OUT_DIR / "labels" / f"{r.name}.json"))["eyes"]
        R, ppm0 = dv.face_frame(E0), dv.binocular_scale(E0)
        ppmf = dv.binocular_scale(Ef)
        s = mm["side"]
        ts = -1.0 if s == "OD" else 1.0
        d = dict(name=r.name, mag=int(r.mag), hit=bool(r.hit), H=r.H, true_h=r.true_h, err=r.H - r.true_h,
                 scale_ratio=ppmf / ppm0)
        for side in SIDES:
            m0, mf = dv._canthi(E0[side], side)[0], dv._canthi(Ef[side], side)[0]
            # 안쪽 눈구석 귀쪽(+) 이동 mm: 귀쪽으로 잘못 찍히면 a(눈구석→홍채)가 작아져 내편위 쪽으로 읽힌다
            d[f"canthus_{'rot' if side == s else 'fix'}_mm"] = float(ts if side == "OD" else 1.0) * 0 + float(
                (-1.0 if side == "OD" else 1.0) * (R[0] @ (mf - m0))) / ppm0
            c_true = np.asarray(E0[side]["iris"][0]) + (s_i if side == s else 0)
            d[f"iris_{'rot' if side == s else 'fix'}_mm"] = float((-1.0 if side == "OD" else 1.0) * (R[0] @ (np.asarray(Ef[side]["iris"][0]) - c_true))) / ppm0
        rows.append(d)
    d = pd.DataFrame(rows)
    d.to_csv(WORK / "phantom_miss_diag.csv", index=False, encoding="utf-8-sig")
    print("팬텀 자동 경로 (기존 SAM), 돌린 눈 = rot, 그대로 둔 눈 = fix. 값은 귀쪽 + mm, 중앙값 [10%, 90%]")
    q = lambda x: f"{x.median():+.2f} [{x.quantile(.1):+.2f}, {x.quantile(.9):+.2f}]"  # noqa: E731
    for hit, g in d.groupby("hit"):
        print(f"  {'맞힘' if hit else '놓침'} n={len(g)}: 판정 오차 {q(g.err)}Δ | 척도비 {q(g.scale_ratio)} |"
              f" 눈구석 rot {q(g.canthus_rot_mm)} fix {q(g.canthus_fix_mm)} | 홍채 rot {q(g.iris_rot_mm)} fix {q(g.iris_fix_mm)}")
    # 판정 오차를 각 요인으로 설명: 상관
    for c in ("scale_ratio", "canthus_rot_mm", "canthus_fix_mm", "iris_rot_mm", "iris_fix_mm"):
        print(f"  |오차| vs |{c}| 상관 {np.corrcoef(d.err.abs(), (d[c] - (1 if c == 'scale_ratio' else 0)).abs())[0, 1]:+.2f}")
    print("  기존 판정 오차 중앙값(절대) 놓친 사진:", round(d[~d.hit].err.abs().median(), 1), "Δ")
    print("  부호: 놓친 사진 중 내편위 쪽(오차<0)", int((d[~d.hit].err < 0).sum()), "/", int((~d.hit).sum()))


if __name__ == "__main__":
    main()
