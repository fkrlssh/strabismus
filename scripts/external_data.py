"""공개 외부 데이터 준비: 색인 → 비학습 파이프라인 라벨(판정과 같은 빠른 경로) → 학습 모델용 눈 띠 크롭.

외부 데이터는 '학습 vs 비학습' 비교 실험에만 쓴다. 판정용 보정값(data/deviation_calibration.json)에는 넣지 않는다.

받는 곳 (로그인·개인정보 입력 없이 공개 링크로 받음, 각각 별도 폴더에 풀어 둠)
  data/external/kaggle_strabismus_dl/extracted/STRABISMUS/<클래스>/*.jpg
      Kaggle ananthamoorthya/strabismus (MIT) 509장: ESOTROPIA 100 / EXOTROPIA 104 / HYPERTROPIA 102 /
      HYPOTROPIA 93 / NORMAL 110.  웹에서 모은 두 눈 부위 크롭, 인종 혼합, 높이 중앙값 150 px, 편위량 없음.
      (Kaggle druthvikvarma/strabismus-dataset 은 이 509장 + UTKFace 를 합친 사본이라 쓰지 않음)
  data/external/aaf_dl/extracted/All-Age-Faces Dataset/original images/*.jpg
      All-Age-Faces (Cheng et al., 2019; 대부분 아시아인, 2–80세 13,322명, 라이선스 명시 없음 → 연구 비교용으로만)
      중 2–12세 1,373명.  사시 라벨이 없다 → 유병률(소아 약 2–3%)만큼 섞여 있을 수 있는 '정상 추정' 대조군.
      웹 사진이라 시선 방향은 통제되지 않음.  홍채 반경 중앙값 약 8px (우리 촬영 39–202px) → 저해상도.
      --aaf-adults N: 같은 AAF 의 18–50세 N명(aaf_adults)도 처리 → 같은 촬영 조건에서 나이에 따른 정상 a0 비교.
  받는 법: Kaggle 공개 API https://www.kaggle.com/api/v1/datasets/download/ananthamoorthya/strabismus (로그인 불필요),
           AAF https://github.com/JingchunCheng/All-Age-Faces-Dataset 의 Dropbox 링크.

산출 (data/external/work/)
  index.csv                  ext_id, dataset, label(ESO/EXO/HYPER/HYPO/NORMAL, AAF 는 NORMAL_PRESUMED), age, 경로, 검출 여부
  labelme/<dataset>/*.json   자동 라벨 (SAM ViT-B fp16 + 빠른 얼굴 검출 = detect_strabismus.py 기본 경로)
  crops/<dataset>/*.jpg      두 눈 띠 크롭 (Kaggle 사진과 같은 구도: 눈꼬리 바깥 여백 0.35 눈폭, 가로:세로 3.5, 눈 선 수평)
                             우리 임상 사진(clinical)도 data/labelme 라벨로 같은 크롭을 만든다.

실행
    python -I scripts/external_data.py              # 전체 (이어 하기: 이미 만든 JSON 은 건너뜀)
    python -I scripts/external_data.py --aaf-adults 300   # + AAF 성인 300명
    python -I scripts/external_data.py --limit 50   # 데이터셋마다 앞 50장만 (시험용)
"""
from __future__ import annotations

import argparse
import math
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA_DIR, IMG_DIR, LABELME_DIR, SIDES, imread, imwrite, load_json, parse_labelme, save_json  # noqa: E402

EXT_DIR = DATA_DIR / "external"
KAGGLE_DIR = EXT_DIR / "kaggle_strabismus_dl" / "extracted" / "STRABISMUS"
AAF_DIR = EXT_DIR / "aaf_dl" / "extracted" / "All-Age-Faces Dataset" / "original images"
WORK_DIR = EXT_DIR / "work"
KAGGLE_CLASSES = {"ESOTROPIA": "ESO", "EXOTROPIA": "EXO", "HYPERTROPIA": "HYPER", "HYPOTROPIA": "HYPO", "NORMAL": "NORMAL"}
AAF_AGES = (2, 12)
CROP_ASPECT = 3.5          # Kaggle 크롭의 가로:세로 중앙값 (3.2–3.7)
CROP_MARGIN = 0.35         # 양쪽 눈꼬리 바깥 여백 (x 눈 폭)
CROP_MAX_W = 900


AAF_ADULT_AGES = (18, 50)


def _aaf(ages, name, seed):
    out = []
    for p in sorted(AAF_DIR.glob("*.jpg")):
        m = re.match(r"(\d{5})A(\d{2})", p.stem)
        if m and ages[0] <= int(m.group(2)) <= ages[1]:
            out.append(dict(ext_id=f"aaf_{p.stem}", dataset=name, label="NORMAL_PRESUMED", age=int(m.group(2)), path=str(p)))
    return [out[i] for i in np.random.default_rng(seed).permutation(len(out))]


def build_index(aaf_max: int = 0, adults: int = 0) -> pd.DataFrame:
    """AAF 는 일련번호가 성별 순이라 시드 고정으로 섞는다 (중간에 멈추거나 aaf_max 로 줄여도 성별·나이가 고르게).

    adults: AAF 18–50세 중 N명 (같은 촬영 조건에서 소아와 비교해 나이에 따른 정상 a0 변화를 보려는 용도)."""
    rows = []
    for folder, lab in KAGGLE_CLASSES.items():
        for p in sorted((KAGGLE_DIR / folder).glob("*")):
            if p.suffix.lower() in (".jpg", ".jpeg", ".png"):
                rows.append(dict(ext_id=f"kag_{lab}_{p.stem}", dataset="kaggle", label=lab, age=np.nan, path=str(p)))
    kids = _aaf(AAF_AGES, "aaf_kids", 0)
    rows += kids[:aaf_max] if aaf_max else kids
    if adults:
        rows += _aaf(AAF_ADULT_AGES, "aaf_adults", 1)[:adults]
    return pd.DataFrame(rows)


def eye_band(img: np.ndarray, js: dict, aspect=CROP_ASPECT, margin=CROP_MARGIN, max_w=CROP_MAX_W):
    """LabelMe 안검열 다각형 → 두 눈 띠 크롭 (두 눈 중심선이 수평이 되도록 회전). 라벨이 없으면 None."""
    E = parse_labelme(js)["eyes"]
    if any(E[s]["eye"] is None for s in SIDES):
        return None
    c = {s: E[s]["eye"].mean(0) for s in SIDES}
    ang = math.degrees(math.atan2(c["OS"][1] - c["OD"][1], c["OS"][0] - c["OD"][0]))
    ctr = (c["OD"] + c["OS"]) / 2
    M = cv2.getRotationMatrix2D((float(ctr[0]), float(ctr[1])), ang, 1.0)
    pts = cv2.transform(np.vstack([E[s]["eye"] for s in SIDES])[None].astype(np.float64), M)[0]
    ew = np.mean([np.ptp(cv2.transform(E[s]["eye"][None].astype(np.float64), M)[0][:, 0]) for s in SIDES])
    x0, x1 = pts[:, 0].min() - margin * ew, pts[:, 0].max() + margin * ew
    w = x1 - x0
    h = w / aspect
    k = min(1.0, max_w / w)
    ow, oh = int(round(w * k)), int(round(h * k))
    T = np.array([[k, 0, -k * x0], [0, k, -k * (ctr[1] - h / 2)]])
    A = T @ np.vstack([M, [0, 0, 1]])
    return cv2.warpAffine(img, A, (ow, oh), flags=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)


def clinical_crops():
    out = WORK_DIR / "crops" / "clinical"
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    for jp in sorted(LABELME_DIR.glob("*.json")):
        crop = eye_band(imread(IMG_DIR / f"{jp.stem}.jpg"), load_json(jp))
        if crop is not None:
            imwrite(out / f"{jp.stem}.jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
            n += 1
    print(f"임상 사진 크롭 {n}장 → {out}")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=int, default=0, help="데이터셋마다 앞 N장만")
    ap.add_argument("--aaf-max", type=int, default=0, help="AAF 소아 최대 N명 (섞은 순서의 앞 N, 0=전체 1,373)")
    ap.add_argument("--aaf-adults", type=int, default=0, help="AAF 18–50세 N명 추가 (나이에 따른 정상 a0 비교용)")
    ap.add_argument("--accurate", action="store_true", help="SAM ViT-H + 전체 얼굴 검출 (느림)")
    args = ap.parse_args()
    from auto_label import MODEL_PATH, SAM_CKPT, SAM_FAST_CKPT, FaceDetector, SamSegmenter, label_image

    WORK_DIR.mkdir(parents=True, exist_ok=True)
    idx = build_index(args.aaf_max, args.aaf_adults)
    if args.limit:
        idx = idx.groupby("dataset", group_keys=False).head(args.limit).reset_index(drop=True)
    print("색인:", idx.groupby(["dataset", "label"]).size().to_dict())
    clinical_crops()
    det = FaceDetector(MODEL_PATH)
    sam = SamSegmenter(SAM_CKPT if args.accurate else SAM_FAST_CKPT)
    det_ok, t_lab = [], []
    out_csv = WORK_DIR / "index.csv"

    def save(n):          # 처리한 앞 n 행만 저장 (중간 결과도 바로 쓸 수 있게)
        part = idx.iloc[:n].copy()
        part["detect_ok"], part["t_label_s"] = det_ok[:n], np.round(t_lab[:n], 3)
        part.to_csv(out_csv, index=False, encoding="utf-8-sig")
        return part

    t0 = time.perf_counter()
    for i, r in idx.iterrows():
        jdir, cdir = WORK_DIR / "labelme" / r.dataset, WORK_DIR / "crops" / r.dataset
        jdir.mkdir(parents=True, exist_ok=True)
        cdir.mkdir(parents=True, exist_ok=True)
        jp = jdir / f"{r.ext_id}.json"
        img = imread(r.path)
        if jp.exists():
            js, dt = load_json(jp), np.nan
        else:
            t = time.perf_counter()
            js, _ = label_image(img, det, sam, r.ext_id, verbose=False, fast_detect=not args.accurate)
            dt = time.perf_counter() - t
            js["imagePath"] = r.path
            js["imageData"] = None
            save_json(jp, js)
        ok = bool(js.get("shapes"))
        det_ok.append(int(ok))
        t_lab.append(dt)
        if r.dataset == "kaggle":            # Kaggle 은 이미 눈 띠 크롭 → 원본 그대로
            crop = img
        else:
            crop = eye_band(img, js) if ok else None
        if crop is not None:
            imwrite(cdir / f"{r.ext_id}.jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if (i + 1) % 100 == 0:
            save(i + 1)
            print(f"  {i + 1}/{len(idx)}  {time.perf_counter() - t0:.0f}s", flush=True)
    idx = save(len(idx))
    print(idx.groupby("dataset")["detect_ok"].agg(["sum", "count"]).to_string())
    tl = idx["t_label_s"].dropna()
    if len(tl):
        print(f"라벨 시간 중앙값 {tl.median():.2f}s (n={len(tl)})")
    print(f"저장: {out_csv}")


if __name__ == "__main__":
    main()
