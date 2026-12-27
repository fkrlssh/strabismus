"""사진 → 사시 판정: 내사시 / 외사시 / 상사시 / 하사시 + 편위량(Δ, °).

    python scripts/detect_strabismus.py 사진.jpg [사진2.jpg ...]            # 자동 라벨 → 측정
    python scripts/detect_strabismus.py 사진.jpg --glasses                   # 안경 착용 사진 (반사법 끔)
    python scripts/detect_strabismus.py 사진.jpg --accurate                  # 데이터셋 라벨과 같은 ViT-H (느림)
    python scripts/detect_strabismus.py --json outputs/detect/사진.json      # LabelMe 로 고친 라벨로 재측정

출력 (--out, 기본 outputs/detect/)
  <이름>.jpg / <이름>.json     사진 사본 + LabelMe 라벨 (labelme 로 열어 고친 뒤 --json 으로 재측정)
  <이름>_deviation.jpg         시각화 (노란 + = 정상 눈이면 홍채 중심이 있을 자리, 빨간 화살표 = 실제 위치)
  results.csv                  측정값 누적

기본은 빠른 경로(SAM ViT-B fp16 + 빠른 얼굴 검출, 사진당 약 1–2 s).  --accurate 는 ViT-H(사진당 약 3–6 s).
사진 1장 결과는 선별용 참고치다. 반사법(각막 반사 패턴)이 성공하면 σ 가 작아져 신뢰도 high,
반사가 없으면 내안각 기준 기하(합 S + 양안 차 D, 주시안 가설 결합)만으로 판정해 σ ≈ 10–15Δ (medium/low).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, SIDES, imread, imwrite, load_json, save_json  # noqa: E402
from deviation import EYE_KO, draw_deviation, load_cal, measure_labelme  # noqa: E402

OUT_DEFAULT = ROOT / "outputs" / "detect"
DISCLAIMER = ("※ 사진 측정은 선별용 참고치이며 진단이 아닙니다. 간헐성 사시·사위는 사진에 안 보일 수 있어 "
              "가림검사/프리즘 교대가림검사로 확인해야 합니다.")


def report(name, o):
    print(f"\n[{name}]")
    if not o.get("dev_ok"):
        print("  측정 불가:", o.get("dev_reason"))
        return
    f = lambda v: "n/a" if v is None else f"{v:+.0f}Δ"  # noqa: E731
    print("  판정:", o["dev_summary_ko"])
    print(f"  수평 {o['dev_h_pd']:+.1f}Δ ({o['dev_h_deg']:+.1f}°, ±{o['dev_h_sigma_pd']:.0f}Δ)  "
          f"반사법 {f(o.get('dev_h_reflex_pd'))} · 내안각 합 S {f(o.get('dev_h_canthal_pd'))} · 양안 차 D "
          f"{f(o.get('dev_h_asym_pd'))}   (+외편위 / −내편위)")
    print(f"  편위안 가설: 우안 {100 * o['dev_h_p_od']:.0f}% (→{o['dev_h_est_if_od']:+.0f}Δ) / 좌안 "
          f"{100 * (1 - o['dev_h_p_od']):.0f}% (→{o['dev_h_est_if_os']:+.0f}Δ),  관측 일치도 p={o['dev_h_consistency_p']:.2f}")
    print(f"  수직 {o['dev_v_pd']:+.1f}Δ ({o['dev_v_deg']:+.1f}°, ±{o['dev_v_sigma_pd']:.0f}Δ)  "
          f"반사법 {f(o.get('dev_v_reflex_pd'))} · 안각법 {f(o.get('dev_v_canthal_pd'))}   (+우안이 위)")
    print("  눈별(정상 위치 대비): " + " / ".join(
        f"{EYE_KO[s]} 수평 {o[f'{s}_dev_h_pd']:+.0f}Δ 수직 {o[f'{s}_dev_v_pd']:+.0f}Δ" for s in SIDES))
    if not o.get("reg_ok"):
        print(f"  반사법 미사용: {o.get('reg_reason') or '-'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="*", help="정면 얼굴(두 눈) 사진")
    ap.add_argument("--json", nargs="*", default=[], help="LabelMe JSON 으로 재측정")
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT)
    ap.add_argument("--age", type=float, default=None,
                    help="나이(세). 나이별 내안각–홍채 기준거리(a0)를 쓴다. 생략하면 기준 나이 값 + 불확실성 확대")
    ap.add_argument("--glasses", action="store_true", help="안경/시험테 착용 사진 (렌즈 반사 때문에 반사법 사용 안 함)")
    ap.add_argument("--no-sam", action="store_true", help="SAM 없이 (GrabCut, 품질 낮음 ― 권장하지 않음)")
    ap.add_argument("--accurate", action="store_true", help="SAM ViT-H + 전체 얼굴 검출 (데이터셋 라벨과 동일, 느림)")
    ap.add_argument("--periseg", type=Path, nargs="?", const=Path("models/periseg_foldall.pth"), default=None,
                    help="SAM 대신 파인튜닝한 눈 분할 모델 (기본 models/periseg_foldall.pth, README §16)")
    args = ap.parse_args()
    if not args.images and not args.json:
        ap.error("사진 경로 또는 --json 을 주세요")
    cal = load_cal()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    todo = []      # (이름, LabelMe dict, 영상)

    if args.images:
        from auto_label import MODEL_PATH, SAM_CKPT, SAM_FAST_CKPT, FaceDetector, SamSegmenter, label_image
        t0 = time.perf_counter()
        det = FaceDetector(MODEL_PATH)
        ck = SAM_CKPT if args.accurate or not SAM_FAST_CKPT.exists() else SAM_FAST_CKPT
        if args.periseg:
            from periseg import PeriSegmenter
            ck = args.periseg if args.periseg.is_absolute() else Path(__file__).resolve().parents[1] / args.periseg
            sam = PeriSegmenter(ck)
        else:
            sam = None if args.no_sam or not ck.exists() else SamSegmenter(ck)
        print(f"모델 준비 {time.perf_counter() - t0:.1f}s  (분할: {ck.name if sam else '없음'})")
        for p in map(Path, args.images):
            img = imread(p)                      # EXIF 회전 적용된 상태로 읽힘
            stem = p.stem
            imwrite(args.out / f"{stem}.jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 97])
            t = time.perf_counter()
            js, _ = label_image(img, det, sam, stem, {"glasses": args.glasses}, verbose=False,
                                fast_detect=not args.accurate)
            print(f"[{stem}] 라벨 {time.perf_counter() - t:.2f}s")
            js["imagePath"] = f"{stem}.jpg"
            save_json(args.out / f"{stem}.json", js)
            todo.append((stem, js, img))
    for jp in map(Path, args.json):
        js = load_json(jp)
        img = imread((jp.parent / js["imagePath"]).resolve())
        todo.append((jp.stem, js, img))

    for name, js, img in todo:
        t = time.perf_counter()
        o = measure_labelme(js, img, cal, age=args.age)
        o["t_measure_s"] = round(time.perf_counter() - t, 3)
        report(name, o)
        if o.get("dev_ok"):
            imwrite(args.out / f"{name}_deviation.jpg", draw_deviation(img, js, o, cal), [cv2.IMWRITE_JPEG_QUALITY, 92])
        rows.append(dict(name=name, **o))
    res = args.out / "results.csv"
    df = pd.DataFrame(rows)
    if res.exists():
        old = pd.read_csv(res, encoding="utf-8-sig")
        df = pd.concat([old[~old["name"].isin(df["name"])], df], ignore_index=True)
    df.to_csv(res, index=False, encoding="utf-8-sig")
    print(f"\n{DISCLAIMER}\n저장: {args.out}")


if __name__ == "__main__":
    main()
