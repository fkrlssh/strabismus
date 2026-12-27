"""진단: (1) 편위량을 같은 사진끼리 비교 (2) 팬텀에서 홍채 중심 오차 — 기존 SAM vs 팀원, 정답 = 바탕 라벨 + 합성 이동량."""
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
    dv.LABELME_DIR = WORK / "labels_hybrid"
    raw_h = dv.raw_all(base)
    dv.LABELME_DIR = LABELME_DIR
    kb, kh = dv.evaluate_known_alignment(raw_b, base), dv.evaluate_known_alignment(raw_h, base)
    m = kb.merge(kh, on="image_id", suffixes=("_b", "_h"))
    print("편위량 정답 사진: 기존", len(kb), "하이브리드", len(kh), "공통", len(m),
          "| 빠진 사진", sorted(set(kb.image_id) - set(kh.image_id)))
    for s in ("b", "h"):
        e = m[f"model_{s}"] - m[f"truth_{s}"]
        print(f"  공통 {len(m)}장 {s}: MAE {e.abs().mean():.2f} RMSE {np.sqrt((e ** 2).mean()):.2f} ±10 {int((e.abs() <= 10).sum())}")
    print("  참값 차이(반사 정답이 바뀐 정도) 최대", float((m.truth_b - m.truth_h).abs().max()))

    # 팬텀 홍채 중심 오차
    jm = json.loads((WORK / "jm_iris.json").read_text(encoding="utf-8"))
    meta = json.loads((WORK / "phantom_meta.json").read_text(encoding="utf-8"))
    cals = {pid: dv.calibrate(raw_b[raw_b["patient_id"] != pid], base, verbose_notes=False) for pid in pc.BASE_PICK}
    rows = []
    for mm in meta:
        if mm["mode"] != "fixed":
            continue
        js = load_json(LABELME_DIR / f"{mm['image_id']}.json")
        img = imread(IMG_DIR / f"{mm['image_id']}.jpg")
        _, s_i, _ = pc.synth_rotation(img, js, mm["side"], "h", mm["dpd"], cals[mm["patient_id"]])
        E0 = parse_labelme(js)["eyes"]
        ppm = dv.binocular_scale(E0)
        true_c = np.asarray(E0[mm["side"]]["iris"][0]) + s_i
        Ef = parse_labelme(load_json(pc.OUT_DIR / "labels" / f"{mm['name']}.json"))["eyes"]
        e_sam = np.linalg.norm(np.asarray(Ef[mm["side"]]["iris"][0]) - true_c) / ppm if Ef[mm["side"]]["iris"] else np.nan
        r = jm.get(f"phantom/{mm['name']}", {})
        ok = r.get("status") == "ok"
        e_jm = np.linalg.norm(np.asarray(r[mm["side"]][:2]) - true_c) / ppm if ok else np.nan
        # 수평 성분(편위 방향)만
        R = dv.face_frame(E0)
        h_sam = abs(R[0] @ (np.asarray(Ef[mm["side"]]["iris"][0]) - true_c)) / ppm
        h_jm = abs(R[0] @ (np.asarray(r[mm["side"]][:2]) - true_c)) / ppm if ok else np.nan
        rows.append(dict(name=mm["name"], mag=abs(mm["dpd"]), jm_status=r.get("status"), jm_conf=r.get("confidence"),
                         e_sam=e_sam, e_jm=e_jm, h_sam=h_sam, h_jm=h_jm))
    d = pd.DataFrame(rows)
    d.to_csv(WORK / "phantom_iris_error.csv", index=False, encoding="utf-8-sig")
    print("\n팬텀: 돌린 눈의 홍채 중심 수평 오차 (mm, 중앙값) — 1mm ≈ 9Δ")
    for mag, g in d.groupby("mag"):
        both = g.dropna(subset=["h_jm"])
        print(f"  {mag}Δ: 팀원 측정 성공 {len(both)}/{len(g)} | 공통 사진 SAM {both.h_sam.median():.2f} / 팀원 {both.h_jm.median():.2f}"
              f" | 팀원 실패 사진의 SAM {g[g.h_jm.isna()].h_sam.median():.2f} (n={int(g.h_jm.isna().sum())})"
              f" | 팀원이 더 가까운 비율 {(both.h_jm < both.h_sam).mean():.0%}")
    print("  팀원 실패 사유", d[d.jm_status != "ok"].jm_status.value_counts().to_dict())


if __name__ == "__main__":
    main()
