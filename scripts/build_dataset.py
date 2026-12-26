"""LabelMe JSON(라벨 원본) → 학습용 산출물 일괄 생성.

생성물
  data/masks/semantic/<id>.png   시맨틱 마스크 (0 배경 1 흰자위 2 홍채 3 동공 4 주반사 5 기타반사)
  data/masks/side/<id>.png       좌우 마스크 (0 배경 1 OD 안검열 2 OS 안검열)
  data/coco/annotations.json     COCO 인스턴스 분할 + eye 키포인트
  data/labels/<id>.txt           YOLO-seg 폴리곤 (Ultralytics 규칙)
  data/yolo/{data.yaml,train.txt,val.txt,test.txt}
  data/csv/labels.csv            이미지 1행: 진단 라벨 + 분할(split/fold) + 좌우 눈 측정값
  data/csv/eyes.csv              눈 1행: 측정값(long format)
  data/csv/annotations.csv       영역(인스턴스) 1행: bbox / 면적 / 폴리곤
  data/csv/classes.csv           클래스 정의
  data/csv/splits.csv            환자 단위 분할표
  data/overlays/<id>.jpg         검수용 시각화, _review_*.jpg 눈 확대 모음

LabelMe 로 라벨을 수정한 뒤 이 스크립트만 다시 실행하면 모든 산출물이 갱신된다.
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (COCO_DIR, CSV_DIR, DATA_DIR, DIRECTION_ID, EYE_KEYPOINTS, HVID_MM, IMG_DIR,  # noqa: E402
                    INSTANCE_CLASSES, LABELME_DIR, LABELME_PARTS, MASK_DIR, OVERLAY_DIR, ROOT,
                    SEMANTIC_CLASSES, SIDE_CLASSES, SIDES, YOLO_DIR, YOLO_LABEL_DIR, imread,
                    imwrite, list_raw_images, load_json, parse_labelme, save_json)
from deviation import load_cal, measure_all, patient_table  # noqa: E402

SHIFT = 4                      # 서브픽셀 래스터라이즈 (좌표 * 16)
SEED = 42
INST_ID = {n: i for i, n in INSTANCE_CLASSES}
# labels.csv 에 붙일 편위/임상 열 (전체는 data/csv/deviation.csv)
DEV_COLS = ["pdf_no", "gt_pdf_type", "gt_h_dir", "gt_h_eye", "gt_h_state", "gt_h_pd", "gt_h_basis", "gt_v_dir",
            "gt_v_pd", "gt_v_note", "gt_photo_state", "in_scope",
            "dev_ok", "dev_h_pd", "dev_h_deg", "dev_h_type", "dev_h_eye", "dev_h_grade", "dev_h_conf", "dev_h_sigma_pd",
            "dev_h_reflex_pd", "dev_h_canthal_pd", "dev_h_canthal_corr_pd", "dev_h_asym_pd", "dev_h_bias_pd",
            "dev_h_p_od", "dev_h_consistency_p", "qc_warn",
            "dev_v_pd", "dev_v_deg", "dev_v_type", "dev_v_eye", "dev_v_grade", "dev_v_conf", "dev_v_sigma_pd",
            "dev_v_reflex_pd", "dev_v_canthal_pd", "dev_v_rel", "reg_ok", "reg_reason",
            "OD_dev_h_pd", "OS_dev_h_pd", "OD_dev_v_pd", "OS_dev_v_pd", "dev_summary_ko"]


# ============================================================ 래스터라이즈
def _fill(shape, pts):
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [np.round(np.asarray(pts) * (1 << SHIFT)).astype(np.int32)], 1, cv2.LINE_8, SHIFT)
    return m.astype(bool)


def _disk(shape, c, r):
    m = np.zeros(shape, np.uint8)
    cv2.circle(m, tuple(int(round(v * (1 << SHIFT))) for v in c), int(round(r * (1 << SHIFT))),
               1, -1, cv2.LINE_8, SHIFT)
    return m.astype(bool)


IGNORE_INDEX = 255


def rasterize(parsed, h, w, estimated_pupil="keep"):
    """estimated_pupil: 경계가 안 보여 추정한 동공의 시맨틱 마스크 처리
    keep = 동공(3)으로 그림 / iris = 홍채(2)로 둠 / ignore = 255(손실 계산 제외용)
    """
    shape = (h, w)
    sem = np.zeros(shape, np.uint8)
    side_m = np.zeros(shape, np.uint8)
    per = {}
    for k, side in enumerate(SIDES, start=1):
        e = parsed["eyes"][side]
        if e["eye"] is None:
            per[side] = None
            continue
        eye = _fill(shape, e["eye"])
        iris = _disk(shape, *e["iris"]) if e["iris"] else np.zeros(shape, bool)
        pupil = (_disk(shape, *e["pupil"]) & iris) if e["pupil"] else np.zeros(shape, bool)
        reflex = np.zeros(shape, bool)
        for p in e["reflex"]:
            reflex |= _fill(shape, p)
        glint = np.zeros(shape, bool)
        for p in e["glint"]:
            glint |= _fill(shape, p)
        sem[eye] = 1
        sem[eye & iris] = 2
        if not e["pupil_estimated"] or estimated_pupil == "keep":
            sem[eye & pupil] = 3
        elif estimated_pupil == "ignore":
            sem[eye & pupil] = IGNORE_INDEX
        sem[eye & glint] = 5
        sem[eye & reflex] = 4
        side_m[eye] = k
        per[side] = dict(eye=eye, iris_vis=eye & iris, iris_full=iris, pupil_vis=eye & pupil,
                         sclera=eye & ~iris, reflex=eye & reflex, glint=eye & glint & ~reflex)
    return sem, side_m, per


# ============================================================ 측정값
def _nasal_sign(side):
    """영상 x 축에서 코쪽 방향 부호 (OD: +x, OS: -x)."""
    return 1.0 if side == "OD" else -1.0


def _column_extent(mask, x):
    x = int(np.clip(round(x), 0, mask.shape[1] - 1))
    ys = np.flatnonzero(mask[:, x])
    return (ys.min(), ys.max()) if ys.size else (None, None)


def _row_run(mask, y, x):
    """행 y 에서 x 를 포함하는 연속 구간 [x0, x1]."""
    y = int(np.clip(round(y), 0, mask.shape[0] - 1))
    row = mask[y]
    x = int(np.clip(round(x), 0, mask.shape[1] - 1))
    if not row[x]:
        xs = np.flatnonzero(row)
        if not xs.size:
            return None, None
        x = xs[np.argmin(np.abs(xs - x))]
    x0 = x
    while x0 > 0 and row[x0 - 1]:
        x0 -= 1
    x1 = x
    while x1 < len(row) - 1 and row[x1 + 1]:
        x1 += 1
    return x0, x1


def measure_eye(side, e, m):
    """눈 1개 측정값 dict. 길이 단위 mm 는 HVID(11.7mm) 가정으로 환산한 참고값."""
    r = {"side": side}
    if m is None:
        r["has_eye"] = 0
        return r
    r["has_eye"] = 1
    eye = m["eye"]
    ys, xs = np.nonzero(eye)
    r.update(eye_area_px=int(eye.sum()), eye_bbox_x=int(xs.min()), eye_bbox_y=int(ys.min()),
             eye_bbox_w=int(xs.max() - xs.min() + 1), eye_bbox_h=int(ys.max() - ys.min() + 1))
    ns = _nasal_sign(side)

    med, lat = e["medial_canthus"], e["lateral_canthus"]
    if med is None or lat is None:          # 없으면 안검열 좌우 끝점
        ix = np.argsort(xs)
        p_left = np.array([xs[ix[0]], ys[ix[0]]], float)
        p_right = np.array([xs[ix[-1]], ys[ix[-1]]], float)
        med, lat = (p_right, p_left) if side == "OD" else (p_left, p_right)
    r.update(medial_canthus_x=round(float(med[0]), 2), medial_canthus_y=round(float(med[1]), 2),
             lateral_canthus_x=round(float(lat[0]), 2), lateral_canthus_y=round(float(lat[1]), 2))
    fw = float(np.linalg.norm(med - lat))
    r["fissure_width_px"] = round(fw, 2)
    r["canthal_tilt_deg"] = round(float(np.degrees(np.arctan2(med[1] - lat[1], abs(med[0] - lat[0])))), 2)

    if e["iris"] is None:
        return r
    (ic, ir) = e["iris"]
    ppm = 2 * ir / HVID_MM
    r.update(iris_cx=round(float(ic[0]), 2), iris_cy=round(float(ic[1]), 2), iris_r_px=round(ir, 2),
             px_per_mm=round(ppm, 3),
             iris_visible_ratio=round(float(m["iris_vis"].sum() / max(1, m["iris_full"].sum())), 4))
    r["fissure_width_mm"] = round(fw / ppm, 2)
    y0, y1 = _column_extent(eye, ic[0])
    if y0 is not None:
        r["fissure_height_px"] = int(y1 - y0 + 1)
        r["fissure_height_mm"] = round((y1 - y0 + 1) / ppm, 2)

    # 홍채 중심의 안각 축 상대 위치: 0 = 외안각, 1 = 내안각
    u = med - lat
    t = float(np.dot(ic - lat, u) / max(1e-6, np.dot(u, u)))
    r["iris_pos_norm"] = round(t, 4)

    # 흰자위 코쪽/귀쪽 (홍채 중심을 지나는 수직선 기준)
    sc = m["sclera"]
    sy, sx = np.nonzero(sc)
    nasal = ((sx - ic[0]) * ns) > 0
    a_n, a_t = int(nasal.sum()), int((~nasal).sum())
    iris_area = np.pi * ir ** 2
    r.update(sclera_nasal_area_px=a_n, sclera_temporal_area_px=a_t,
             sclera_nasal_area_norm=round(a_n / iris_area, 4), sclera_temporal_area_norm=round(a_t / iris_area, 4),
             sclera_nasal_ratio=round(a_n / max(1, a_n + a_t), 4))
    x0, x1 = _row_run(eye, ic[1], ic[0])
    if x0 is not None:
        left_w = max(0.0, (ic[0] - ir) - x0)
        right_w = max(0.0, x1 - (ic[0] + ir))
        nas_w, tem_w = (right_w, left_w) if side == "OD" else (left_w, right_w)
        r.update(sclera_nasal_width_mm=round(nas_w / ppm, 2), sclera_temporal_width_mm=round(tem_w / ppm, 2))

    # 동공
    if e["pupil"] is not None:
        (pc, pr) = e["pupil"]
        r.update(pupil_cx=round(float(pc[0]), 2), pupil_cy=round(float(pc[1]), 2), pupil_r_px=round(pr, 2),
                 pupil_diameter_mm=round(2 * pr / ppm, 2), pupil_iris_ratio=round(pr / ir, 4),
                 pupil_estimated=int(e["pupil_estimated"]),
                 pupil_dx_nasal_mm=round((pc[0] - ic[0]) * ns / ppm, 3),
                 pupil_dy_up_mm=round(-(pc[1] - ic[1]) / ppm, 3))
        ref_c = pc
    else:
        ref_c = ic

    # 각막반사 (Hirschberg): 동공 중심 대비 반사점 변위. +nasal → 외편위 방향, -nasal → 내편위 방향
    r["n_glints"] = len(e["glint"])
    rm = m["reflex"]
    if rm.any():
        ry, rx = np.nonzero(rm)
        rc = np.array([rx.mean(), ry.mean()])
        r.update(reflex_detected=1, reflex_x=round(float(rc[0]), 2), reflex_y=round(float(rc[1]), 2),
                 reflex_area_px=int(rm.sum()),
                 reflex_dx_nasal_mm=round(float((rc[0] - ref_c[0]) * ns / ppm), 3),
                 reflex_dy_up_mm=round(float(-(rc[1] - ref_c[1]) / ppm), 3))
        y0, y1 = _column_extent(eye, rc[0])
        if y0 is not None:      # MRD1/MRD2: 반사점 ↔ 위/아래 눈꺼풀 거리
            r["mrd1_mm"] = round(float((rc[1] - y0) / ppm), 2)
            r["mrd2_mm"] = round(float((y1 - rc[1]) / ppm), 2)
    else:
        r["reflex_detected"] = 0
    return r


def qa_flags(js, meas):
    """자동 라벨의 신뢰도가 낮은 지점 → 사람 검수 우선순위용 사유 목록."""
    out = []
    auto = js.get("auto_label", {})
    var = auto.get("variant") or ""
    if not auto.get("eyes"):
        out.append("no_auto_label")
    if "(n=" in var:
        n = int(var.split("(n=")[1].split("/")[0])
        if n <= 2:
            out.append("face_detect_low_support")
    if js.get("flags", {}).get("trial_frame"):
        out.append("trial_frame")
    for side, m in auto.get("eyes", {}).items():
        if not str(m.get("eye_source", "")).startswith("sam"):
            out.append(f"eye_fallback_{side}")
        if not str(m.get("iris_source", "")).startswith("sam"):
            out.append(f"iris_fallback_{side}")
        if m.get("iris_fit_iou") is not None and m["iris_fit_iou"] < 0.85:
            out.append(f"iris_iou_low_{side}")
        if m.get("iris_radius_from"):
            out.append(f"iris_radius_from_{m['iris_radius_from']}_{side}")
        if m.get("iris_prompt") == "dark_blob":
            out.append(f"iris_relocated_{side}")
    for side in SIDES:
        if not meas[side].get("has_eye"):
            out.append(f"missing_eye_{side}")
    ro, rs = meas["OD"].get("iris_r_px"), meas["OS"].get("iris_r_px")
    if ro and rs and abs(ro / rs - 1) > 0.08:
        out.append("lr_iris_size_mismatch")
    return out


# ============================================================ COCO / YOLO 인스턴스
def mask_polygons(mask, min_area=8.0, eps=0.6):
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = []
    for c in cnts:
        if cv2.contourArea(c) < min_area:
            continue
        p = cv2.approxPolyDP(c.astype(np.float32), eps, True)[:, 0, :]
        if len(p) >= 3:
            out.append(p.astype(np.float64))
    return out


def _bbox(mask):
    ys, xs = np.nonzero(mask)
    return [int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)]


def instances_for_image(parsed, per):
    """(category, side, part, mask, extra) 리스트."""
    inst = []
    for side in SIDES:
        m = per.get(side)
        if m is None:
            continue
        e = parsed["eyes"][side]
        inst.append(("eye", side, "", m["eye"], {}))
        # 흰자위는 연결 성분별로 코쪽/귀쪽 구분
        n, lab = cv2.connectedComponents(m["sclera"].astype(np.uint8))
        ic = e["iris"][0] if e["iris"] else None
        for i in range(1, n):
            comp = lab == i
            if comp.sum() < 20:
                continue
            part = ""
            if ic is not None:
                xs = np.nonzero(comp)[1]
                part = "nasal" if (xs.mean() - ic[0]) * _nasal_sign(side) > 0 else "temporal"
            inst.append(("sclera", side, part, comp, {}))
        if e["iris"] and m["iris_vis"].any():
            c, r = e["iris"]
            inst.append(("iris", side, "", m["iris_vis"], {"circle": [round(float(c[0]), 2), round(float(c[1]), 2), round(r, 2)]}))
        if e["pupil"] and m["pupil_vis"].any():
            c, r = e["pupil"]
            inst.append(("pupil", side, "estimated" if e["pupil_estimated"] else "", m["pupil_vis"],
                         {"circle": [round(float(c[0]), 2), round(float(c[1]), 2), round(r, 2)]}))
        if m["reflex"].any():
            inst.append(("corneal_reflex", side, "", m["reflex"], {}))
        n, lab = cv2.connectedComponents(m["glint"].astype(np.uint8))
        for i in range(1, n):
            inst.append(("glint", side, "", lab == i, {}))
    return inst


def eye_keypoints(e, meas):
    kps = []
    for name in EYE_KEYPOINTS:
        p = None
        if name in ("medial_canthus", "lateral_canthus") and f"{name}_x" in meas:
            p = (meas[f"{name}_x"], meas[f"{name}_y"])
        elif name == "iris_center" and e["iris"]:
            p = e["iris"][0]
        elif name == "pupil_center" and e["pupil"]:
            p = e["pupil"][0]
        elif name == "reflex_center" and meas.get("reflex_detected"):
            p = (meas["reflex_x"], meas["reflex_y"])
        kps += [round(float(p[0]), 2), round(float(p[1]), 2), 2] if p is not None else [0, 0, 0]
    return kps


# ============================================================ 시각화
def draw_overlay(img, sem, parsed):
    vis = img.copy()
    color = np.zeros((256, 3), np.uint8)
    for i, _, _, rgb in SEMANTIC_CLASSES:
        color[i] = rgb[::-1]                                               # RGB→BGR
    color[IGNORE_INDEX] = (128, 128, 128)
    fill = color[sem]
    a = np.where(sem[..., None] > 0, 0.35, 0.0)
    vis = (vis * (1 - a) + fill * a).astype(np.uint8)
    t = max(1, int(round(max(img.shape[:2]) / 800)))
    for side in SIDES:
        e = parsed["eyes"][side]
        if e["eye"] is not None:
            cv2.polylines(vis, [np.round(e["eye"]).astype(np.int32)], True, (0, 255, 255), t)
        if e["iris"]:
            c, r = e["iris"]
            cv2.circle(vis, tuple(np.round(c).astype(int)), int(round(r)), (0, 220, 0), t)
            cv2.drawMarker(vis, tuple(np.round(c).astype(int)), (0, 220, 0), cv2.MARKER_CROSS, 6 * t, t)
        if e["pupil"]:
            c, r = e["pupil"]
            col = (0, 140, 255) if e["pupil_estimated"] else (0, 0, 255)
            cv2.circle(vis, tuple(np.round(c).astype(int)), int(round(r)), col, t)
        for p in e["reflex"]:
            cv2.polylines(vis, [np.round(p).astype(np.int32)], True, (255, 255, 0), t)
        for p in e["glint"]:
            cv2.polylines(vis, [np.round(p).astype(np.int32)], True, (255, 0, 255), t)
        for k, col in (("medial_canthus", (255, 0, 0)), ("lateral_canthus", (255, 128, 0))):
            if e[k] is not None:
                cv2.circle(vis, tuple(np.round(e[k]).astype(int)), 3 * t, col, -1)
        if e["eye"] is not None:
            x, y = np.round(e["eye"].min(0)).astype(int)
            cv2.putText(vis, side, (x, max(12 * t, y - 4 * t)), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * t, (0, 255, 255), t)
    return vis


def eye_crops(vis, img, parsed, iid, height=150):
    tiles = []
    for side in SIDES:
        e = parsed["eyes"][side]
        if e["eye"] is None:
            continue
        x0, y0 = e["eye"].min(0)
        x1, y1 = e["eye"].max(0)
        w = x1 - x0
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        half_w, half_h = 0.75 * w, 0.45 * w
        X0, X1 = int(max(0, cx - half_w)), int(min(img.shape[1], cx + half_w))
        Y0, Y1 = int(max(0, cy - half_h)), int(min(img.shape[0], cy + half_h))
        for src in (img, vis):
            c = src[Y0:Y1, X0:X1]
            k = height / c.shape[0]
            tiles.append(cv2.resize(c, (int(c.shape[1] * k), height), interpolation=cv2.INTER_AREA))
    if not tiles:
        return None
    row = np.concatenate(tiles, 1)
    cv2.putText(row, iid, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
    cv2.putText(row, iid, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return row


def save_review_sheets(rows, out_dir, per_sheet=12):
    for f in out_dir.glob("_review_*.jpg"):
        f.unlink()
    if not rows:
        return
    width = max(r.shape[1] for r in rows)
    rows = [cv2.copyMakeBorder(r, 0, 4, 0, width - r.shape[1], cv2.BORDER_CONSTANT, value=(40, 40, 40)) for r in rows]
    for i in range(0, len(rows), per_sheet):
        imwrite(out_dir / f"_review_{i // per_sheet + 1:02d}.jpg", np.concatenate(rows[i:i + per_sheet], 0),
                [cv2.IMWRITE_JPEG_QUALITY, 88])


# ============================================================ 데이터 분할 (환자 단위)
def assign_splits(img_df, n_folds=4, val_frac=0.15, test_frac=0.15):
    from sklearn.model_selection import StratifiedGroupKFold
    pat = img_df.groupby("patient_id").agg(n=("image_id", "size"), direction=("deviation_direction", "first"),
                                           code=("diagnosis_code", "first")).reset_index()
    # --- k-fold (교차검증 권장: 환자 수가 적음)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=SEED)
        fold_of = {}
        for f, (_, te) in enumerate(sgkf.split(img_df, img_df["deviation_direction"], img_df["patient_id"])):
            for pid in img_df.iloc[te]["patient_id"].unique():
                fold_of[pid] = f
    pat["fold"] = pat["patient_id"].map(fold_of)

    # --- 고정 hold-out: 이미지 비율 목표에 가깝고, val/test 에 eso·exo 환자가 모두 들어가도록 탐색
    rng = np.random.default_rng(SEED)
    total = pat["n"].sum()
    biggest = int(pat["n"].idxmax())
    n_eso = (pat["direction"] == "eso").sum()
    n_exo = (pat["direction"] == "exo").sum()
    best, best_cost = None, np.inf
    for _ in range(20000):
        a = rng.choice(np.array(["train", "val", "test"]), size=len(pat), p=[0.6, 0.2, 0.2])
        a[biggest] = "train"
        cost = 0.0
        for s, target in (("val", val_frac), ("test", test_frac)):
            sel = a == s
            cost += (pat.loc[sel, "n"].sum() / total - target) ** 2
            d = pat.loc[sel, "direction"]
            if n_eso >= 3 and (d == "eso").sum() == 0:
                cost += 1
            if n_exo >= 3 and (d == "exo").sum() == 0:
                cost += 1
        if (pat.loc[a == "train", "direction"] == "eso").sum() == 0:
            cost += 1
        if cost < best_cost:
            best, best_cost = a.copy(), cost
    pat["split"] = best
    return pat


# ============================================================ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-overlay", action="store_true", help="시각화 생략(빠름)")
    ap.add_argument("--include-excluded", action="store_true", help="exclude 플래그 이미지도 포함")
    ap.add_argument("--estimated-pupil", choices=["keep", "iris", "ignore"], default="keep",
                    help="추정 동공(경계 불명확)의 시맨틱 마스크 처리 (기본 keep)")
    args = ap.parse_args()

    raw = {meta["image_id"]: meta for _, meta in list_raw_images()}
    for d in (MASK_DIR / "semantic", MASK_DIR / "side", YOLO_LABEL_DIR, YOLO_DIR, COCO_DIR, CSV_DIR, OVERLAY_DIR):
        d.mkdir(parents=True, exist_ok=True)

    img_rows, eye_rows, ann_rows, review_rows = [], [], [], []
    coco = dict(info=dict(description="Strabismus eye-part dataset (auto pre-annotation + review)", version="1.0"),
                images=[], annotations=[],
                categories=[dict(id=i, name=n, supercategory="eye",
                                 **({"keypoints": EYE_KEYPOINTS, "skeleton": []} if n == "eye" else {}))
                            for i, n in INSTANCE_CLASSES])
    ann_id = 1
    jfiles = sorted(LABELME_DIR.glob("*.json"))
    if not jfiles:
        sys.exit("LabelMe JSON 이 없습니다. 먼저 scripts/auto_label.py 를 실행하세요.")

    for img_idx, jp in enumerate(jfiles, start=1):
        iid = jp.stem
        js = load_json(jp)
        flags = js.get("flags", {})
        if flags.get("exclude") and not args.include_excluded:
            print(f"[skip] {iid}: exclude 플래그")
            continue
        if iid not in raw:
            print(f"[warn] {iid}: dataset/ 에 원본이 없음 - 건너뜀")
            continue
        img_path = IMG_DIR / f"{iid}.jpg"
        h, w = js["imageHeight"], js["imageWidth"]
        parsed = parse_labelme(js)
        if parsed["unknown"]:
            print(f"[warn] {iid}: 알 수 없는 라벨/형식 무시 {parsed['unknown']}")
        sem, side_m, per = rasterize(parsed, h, w, args.estimated_pupil)
        imwrite(MASK_DIR / "semantic" / f"{iid}.png", sem)
        imwrite(MASK_DIR / "side" / f"{iid}.png", side_m)

        # ---- 측정값
        meas = {}
        auto = js.get("auto_label", {}).get("eyes", {})
        for side in SIDES:
            mrow = measure_eye(side, parsed["eyes"][side], per.get(side))
            am = auto.get(side, {})
            mrow.update(eye_source=am.get("eye_source", ""), iris_source=am.get("iris_source", ""))
            meas[side] = mrow
            eye_rows.append(dict(image_id=iid, patient_id=raw[iid]["patient_id"], **mrow))

        # ---- COCO / YOLO / annotations.csv
        coco["images"].append(dict(id=img_idx, file_name=f"{iid}.jpg", width=w, height=h))
        yolo_lines = []
        for cat, side, part, mask, extra in instances_for_image(parsed, per):
            polys = mask_polygons(mask)
            if not polys:
                continue
            area = int(mask.sum())
            bbox = _bbox(mask)
            ann = dict(id=ann_id, image_id=img_idx, category_id=INST_ID[cat], iscrowd=0, area=area, bbox=bbox,
                       segmentation=[[round(float(v), 2) for v in p.ravel()] for p in polys],
                       attributes=dict(side=side, part=part, **extra))
            if cat == "eye":
                kps = eye_keypoints(parsed["eyes"][side], meas[side])
                ann.update(keypoints=kps, num_keypoints=int(sum(1 for v in kps[2::3] if v > 0)))
            coco["annotations"].append(ann)
            ann_rows.append(dict(image_id=iid, annotation_id=ann_id, side=side, category=cat,
                                 category_id=INST_ID[cat], part=part, area_px=area, bbox_x=bbox[0], bbox_y=bbox[1],
                                 bbox_w=bbox[2], bbox_h=bbox[3],
                                 circle=json.dumps(extra.get("circle")) if "circle" in extra else "",
                                 polygon=json.dumps([[round(float(v), 1) for v in p.ravel()] for p in polys])))
            ann_id += 1
            for p in polys:
                norm = np.clip(p / [w, h], 0, 1)
                yolo_lines.append(f"{INST_ID[cat] - 1} " + " ".join(f"{v:.6f}" for v in norm.ravel()))
        (YOLO_LABEL_DIR / f"{iid}.txt").write_text("\n".join(yolo_lines) + ("\n" if yolo_lines else ""),
                                                   encoding="utf-8")

        # ---- 이미지 행
        meta = raw[iid]
        row = dict(image_id=iid, image_path=img_path.relative_to(ROOT).as_posix(),
                   original_path=meta["original_path"],
                   labelme_path=jp.relative_to(ROOT).as_posix(),
                   semantic_mask_path=(MASK_DIR / "semantic" / f"{iid}.png").relative_to(ROOT).as_posix(),
                   side_mask_path=(MASK_DIR / "side" / f"{iid}.png").relative_to(ROOT).as_posix(),
                   yolo_label_path=(YOLO_LABEL_DIR / f"{iid}.txt").relative_to(ROOT).as_posix(),
                   **{k: meta[k] for k in ("patient_id", "visit_no", "date", "age", "sex", "diagnosis_ko",
                                           "diagnosis_code", "diagnosis_en", "diagnosis_id", "deviation_direction",
                                           "direction_id", "deviation_type", "deviation_type_id")},
                   width=w, height=h,
                   glasses=int(flags.get("glasses", False)), trial_frame=int(flags.get("trial_frame", False)),
                   face_mask=int(flags.get("face_mask", False)), reviewed=int(flags.get("reviewed", False)),
                   auto_variant=js.get("auto_label", {}).get("variant", ""))
        for side in SIDES:
            for k, v in meas[side].items():
                if k != "side":
                    row[f"{side}_{k}"] = v
        # 좌우 비대칭 / 양안 지표
        od, os_ = meas["OD"], meas["OS"]
        for k in ("iris_pos_norm", "sclera_nasal_ratio", "reflex_dx_nasal_mm", "pupil_iris_ratio", "fissure_height_mm"):
            if k in od and k in os_:
                row[f"asym_{k}"] = round(od[k] - os_[k], 4)
        row["qa_flags"] = ";".join(qa_flags(js, meas))
        row["needs_review"] = int(bool(row["qa_flags"]) and not row["reviewed"])
        if "px_per_mm" in od and "px_per_mm" in os_:
            ppm = (od["px_per_mm"] + os_["px_per_mm"]) / 2
            a = np.array([od.get("pupil_cx", od["iris_cx"]), od.get("pupil_cy", od["iris_cy"])])
            b = np.array([os_.get("pupil_cx", os_["iris_cx"]), os_.get("pupil_cy", os_["iris_cy"])])
            row["ipd_mm"] = round(float(np.linalg.norm(a - b) / ppm), 2)
        img_rows.append(row)

        if not args.no_overlay:
            img = imread(img_path)
            vis = draw_overlay(img, sem, parsed)
            k = min(1.0, 1600 / max(h, w))
            imwrite(OVERLAY_DIR / f"{iid}.jpg", cv2.resize(vis, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
                    if k < 1 else vis, [cv2.IMWRITE_JPEG_QUALITY, 90])
            rr = eye_crops(vis, img, parsed, iid)
            if rr is not None:
                review_rows.append(rr)
        print(f"[ok] {iid}")

    # ---- 분할
    img_df = pd.DataFrame(img_rows)
    pat = assign_splits(img_df)
    img_df = img_df.merge(pat[["patient_id", "split", "fold"]], on="patient_id", how="left")

    # ---- 편위 측정(deviation.py) + PDF 임상 정답(clinical.py)
    print("\n편위 측정 중 (반사 패턴 정합 + 안각법) ...")
    dcal = load_cal()
    dev = measure_all(dcal, overlay=not args.no_overlay)
    dev.to_csv(CSV_DIR / "deviation.csv", index=False, encoding="utf-8-sig")
    patient_table(dev, dcal).to_csv(CSV_DIR / "deviation_patient.csv", index=False, encoding="utf-8-sig")
    img_df = img_df.merge(dev[["image_id"] + [c for c in DEV_COLS if c in dev.columns]], on="image_id", how="left")
    img_df["gt_h_dir_id"] = img_df["gt_h_dir"].map(DIRECTION_ID).fillna(-1).astype(int)
    front = ["image_id", "split", "fold", "patient_id", "diagnosis_code", "diagnosis_id", "gt_h_pd", "gt_h_dir",
             "dev_h_pd", "dev_h_type", "dev_h_eye", "dev_h_conf", "dev_v_pd", "dev_v_type", "dev_v_eye", "dev_v_conf",
             "needs_review", "qa_flags"]
    img_df = img_df[front + [c for c in img_df.columns if c not in front]]
    eye_df = pd.DataFrame(eye_rows).merge(img_df[["image_id", "split", "fold", "diagnosis_code"]], on="image_id")

    # ---- 저장
    enc = "utf-8-sig"   # 엑셀에서 한글 깨짐 방지
    img_df.to_csv(CSV_DIR / "labels.csv", index=False, encoding=enc)
    eye_df.to_csv(CSV_DIR / "eyes.csv", index=False, encoding=enc)
    pd.DataFrame(ann_rows).to_csv(CSV_DIR / "annotations.csv", index=False, encoding=enc)
    pat.rename(columns={"n": "n_images"}).to_csv(CSV_DIR / "splits.csv", index=False, encoding=enc)
    cls = ([dict(type="semantic_mask", id=i, name=n, description=d, color_rgb=str(c)) for i, n, d, c in SEMANTIC_CLASSES]
           + [dict(type="side_mask", id=i, name=n, description="", color_rgb="") for i, n in SIDE_CLASSES]
           + [dict(type="instance(coco_id / yolo_id=coco_id-1)", id=i, name=n, description="", color_rgb="")
              for i, n in INSTANCE_CLASSES]
           + [dict(type=f"labelme({st})", id="", name=f"{p}_OD / {p}_OS", description=d, color_rgb="")
              for p, (st, d) in LABELME_PARTS.items()])
    pd.DataFrame(cls).to_csv(CSV_DIR / "classes.csv", index=False, encoding=enc)
    save_json(COCO_DIR / "annotations.json", coco)

    # ---- YOLO
    for s in ("train", "val", "test"):
        ids = img_df.loc[img_df["split"] == s, "image_id"]
        (YOLO_DIR / f"{s}.txt").write_text("".join(f"../images/{i}.jpg\n" for i in ids), encoding="utf-8")
    names = "\n".join(f"  {i - 1}: {n}" for i, n in INSTANCE_CLASSES)
    (YOLO_DIR / "data.yaml").write_text(
        f"# Ultralytics YOLO-seg 설정 (경로는 이 파일 기준)\npath: {YOLO_DIR.as_posix()}\n"
        f"train: train.txt\nval: val.txt\ntest: test.txt\nnames:\n{names}\n", encoding="utf-8")

    if not args.no_overlay:
        save_review_sheets(review_rows, OVERLAY_DIR)

    # ---- 요약
    print("\n=== 요약 ===")
    print(f"이미지 {len(img_df)}장 / 환자 {img_df['patient_id'].nunique()}명 / 인스턴스 {len(ann_rows)}개")
    print(img_df.groupby("split").agg(images=("image_id", "size"), patients=("patient_id", "nunique")).to_string())
    print(pat[["patient_id", "code", "n", "split", "fold"]].to_string(index=False))
    d = img_df[img_df["dev_ok"] == 1]
    print(f"편위 측정 {len(d)}장: 수평 {d['dev_h_type'].value_counts().to_dict()} / "
          f"수직 {d['dev_v_type'].value_counts().to_dict()} / 반사법 성공 {int(d['reg_ok'].sum())}장 "
          f"(상세: data/csv/deviation.csv, 환자별: deviation_patient.csv)")


if __name__ == "__main__":
    main()
