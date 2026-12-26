"""해상도 점검: 우리 사진을 줄여(홍채 반경 r px) 같은 판정 경로로 다시 재면 결과가 얼마나 흔들리나.

외부 사진(웹 얼굴 등)은 홍채 반경이 5–30px 로 우리 촬영(39–202px)보다 훨씬 작다. 저해상도 QC 경고·반사법 끄기
경계(deviation.py `min_iris_r_px`)의 근거를 우리 사진으로 직접 잰다.

방법: 대상 환자(간헐성 제외) 사진을 r = 8/12/16/20/30/45px 가 되도록 INTER_AREA 로 축소 → JPEG 90 → 빠른 경로 자동 라벨
(SAM ViT-B + 빠른 얼굴 검출) → 측정·판정(새 사람 조건, 환자 편향 보정 없음).
기준은 데이터셋 라벨(data/labelme, ViT-H, 원해상도)을 같은 보정·같은 조건으로 잰 값. '원해상도' 행은 빠른 경로 자체의 차이.
수평·수직 차이는 저해상도 게이트를 끈 상태(반사법 포함)와 켠 상태 둘 다 본다.

    python -I scripts/resolution_check.py
산출: outputs/resolution_check/resolution.csv, summary.md
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CSV_DIR, HVID_MM, IMG_DIR, LABELME_DIR, ROOT, load_json, save_json  # noqa: E402
from deviation import finalize, load_cal, raw_measure  # noqa: E402

OUT_DIR = ROOT / "outputs" / "resolution_check"
TARGETS = (8, 12, 16, 20, 30, 45)
TRUTH = {"02": "ESO", "11": "EXO", "12": "EXO", "03": "NORMAL", "09": "NORMAL", "10": "NORMAL"}


def htype(o):
    return None if not o.get("dev_ok") else {"ortho": "NORMAL", "eso": "ESO", "exo": "EXO"}[o["dev_h_type"]]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    from auto_label import MODEL_PATH, SAM_FAST_CKPT, FaceDetector, SamSegmenter, label_image
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cal = load_cal()
    cal_nogate = {**cal, "min_iris_r_px": 0.0}
    dev = pd.read_csv(CSV_DIR / "deviation.csv", encoding="utf-8-sig", dtype={"patient_id": str})
    dev = dev[(dev["in_scope"] == 1) & (dev["dev_ok"] == 1)]
    det, sam = FaceDetector(MODEL_PATH), SamSegmenter(SAM_FAST_CKPT)
    rows = []
    t0 = time.perf_counter()
    for n, r in enumerate(dev.itertuples()):
        img0 = cv2.imread(str(IMG_DIR / f"{r.image_id}.jpg"))
        r0 = float(r.px_per_mm) * HVID_MM / 2
        flags = {"glasses": bool(r.glasses), "trial_frame": bool(r.trial_frame)}
        for rt in (None,) + TARGETS:
            if rt is not None and rt >= r0:
                continue
            if rt is None:
                img = img0
            else:
                k = rt / r0
                small = cv2.resize(img0, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
                img = cv2.imdecode(cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 90])[1], cv2.IMREAD_COLOR)
            jp = OUT_DIR / "labels" / f"{r.image_id}_r{rt or 0}.json"
            if jp.exists():
                js = load_json(jp)
            else:
                js, _ = label_image(img, det, sam, r.image_id, flags, verbose=False, fast_detect=True)
                jp.parent.mkdir(parents=True, exist_ok=True)
                save_json(jp, js)
            for gate, c in (("off", cal_nogate), ("on", cal)):
                o = finalize({**raw_measure(js, img, c), "age": getattr(r, "age", None)}, c)
                rows.append(dict(image_id=r.image_id, patient_id=r.patient_id, r_target=rt or 0, r_orig=round(r0, 1), gate=gate,
                                 dev_ok=o.get("dev_ok"), r_meas=round(o["px_per_mm"] * HVID_MM / 2, 1) if o.get("dev_ok") else None,
                                 H=o.get("dev_h_pd"), V=o.get("dev_v_pd"), v_type=o.get("dev_v_type"), h_type=htype(o),
                                 conf=o.get("dev_h_conf"), reg_ok=o.get("reg_ok"), truth=TRUTH.get(r.patient_id),
                                 a_mean=(o["OD_iris_a_temporal_mm"] + o["OS_iris_a_temporal_mm"]) / 2 if o.get("dev_ok") else None))
        # 기준: 데이터셋 라벨(ViT-H) 원해상도
        js = load_json(LABELME_DIR / f"{r.image_id}.json")
        for gate, c in (("off", cal_nogate), ("on", cal)):
            o = finalize({**raw_measure(js, img0, c), "age": getattr(r, "age", None)}, c)
            rows.append(dict(image_id=r.image_id, patient_id=r.patient_id, r_target=-1, r_orig=round(r0, 1), gate=gate,
                             dev_ok=o.get("dev_ok"), r_meas=round(o["px_per_mm"] * HVID_MM / 2, 1), H=o.get("dev_h_pd"),
                             V=o.get("dev_v_pd"), v_type=o.get("dev_v_type"), h_type=htype(o), conf=o.get("dev_h_conf"),
                             reg_ok=o.get("reg_ok"), truth=TRUTH.get(r.patient_id),
                             a_mean=(o["OD_iris_a_temporal_mm"] + o["OS_iris_a_temporal_mm"]) / 2))
        print(f"  {n + 1}/{len(dev)} {time.perf_counter() - t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "resolution.csv", index=False, encoding="utf-8-sig")
    summarize(df)


def summarize(df):
    base = df[(df["r_target"] == -1)].set_index(["image_id", "gate"])
    df = df[df["r_target"] >= 0]
    L = ["## 해상도별 판정 흔들림 (기준 = 데이터셋 라벨(ViT-H) 원해상도, 같은 보정·새 사람 조건, 대상 환자 사진)", "",
         "| 홍채 반경 | 게이트 | n | 측정 성공 | \\|ΔH\\| 중앙값 | \\|ΔH\\| 90% | \\|ΔH\\|>10Δ | 수평 판정 일치 | 반사법 성공 | 신뢰도 medium↑ | "
         "정상 사진 특이도 | 사시 사진 민감도 | a0 중앙값 변화 |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for rt in sorted(df["r_target"].unique()):
        for gate in ("off", "on"):
            s = df[(df["r_target"] == rt) & (df["gate"] == gate)].copy()
            b = base.reindex(list(zip(s["image_id"], s["gate"])))
            ok = (s["dev_ok"] == 1).to_numpy() & (b["dev_ok"] == 1).to_numpy()
            dH = np.abs(s["H"].to_numpy(float) - b["H"].to_numpy(float))[ok]
            agree = (s["h_type"].to_numpy() == b["h_type"].to_numpy())[ok]
            t = s[s["truth"].notna() & (s["dev_ok"] == 1)]
            spec = (t.loc[t["truth"] == "NORMAL", "h_type"] == "NORMAL").mean()
            sens = (t.loc[t["truth"] != "NORMAL", "h_type"] == t.loc[t["truth"] != "NORMAL", "truth"]).mean()
            hi = s["conf"].isin(["medium", "high"]).mean()
            lab = "원해상도(빠른 경로)" if rt == 0 else f"{rt}px"
            L.append(f"| {lab} | {gate} | {len(s)} | {100 * (s['dev_ok'] == 1).mean():.0f}% | "
                     + (f"{np.median(dH):.1f}Δ | {np.percentile(dH, 90):.1f}Δ | {100 * (dH > 10).mean():.0f}% | {100 * agree.mean():.0f}%"
                        if len(dH) else "- | - | - | -")
                     + f" | {100 * (s['reg_ok'] == 1).mean():.0f}% | {100 * hi:.0f}% | {100 * spec:.0f}% | {100 * sens:.0f}% | "
                     f"{np.nanmedian(s['a_mean'].to_numpy(float)[ok] - b['a_mean'].to_numpy(float)[ok]):+.2f} mm |")
    L += ["", "게이트 off = 저해상도 경고·반사법 끄기 없이 잰 값, on = deviation.py 기본(홍채 반경 < min_iris_r_px 이면 QC 경고 + 반사법 끔).",
          "정상 사진 = 03·09·10 (사진 시점 정렬), 사시 사진 = 02·11·12 (수평 유형 일치)."]
    (OUT_DIR / "summary.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--summary":
        sys.stdout.reconfigure(encoding="utf-8")
        summarize(pd.read_csv(OUT_DIR / "resolution.csv", encoding="utf-8-sig", dtype={"patient_id": str}))
    else:
        main()
