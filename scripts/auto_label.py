"""원본 이미지 → LabelMe JSON 자동 사전 라벨링(pre-annotation).

처리 단계 (눈마다)
  1. MediaPipe FaceLandmarker(홍채 포함 478점)로 눈 윤곽·홍채 초기 위치 추정
     - 눈 부위만 잘린 사진이 많아 배율 x 패딩 변형으로 검출 후 합의(consensus) 결과 사용
  2. 눈 폭이 320px 이 되도록 ROI 정규화
  3. 반사광(specular) 검출 → inpaint 로 제거한 영상 생성
  4. SAM(Segment Anything, ViT-H)에 점/상자 프롬프트 → 안검열 마스크, 보이는 홍채 마스크
     (후보 3개 다수결. SAM 이 없으면 GrabCut 으로 대체)
  5. 보이는 홍채 경계 중 흰자위와 맞닿은 점만으로 RANSAC 원 적합 → Daugman 적분-미분 연산자로 미세 보정
  6. 동공: Daugman 원 탐색(갈색 홍채 대비가 가장 큰 R 채널). 대비가 약하면 홍채 동심원 추정 + 'estimated' 표시
  7. 각막 영역 안의 밝은 점 → 주 각막반사(reflex) 1개 + 기타 반사(glint)
  8. 안검열 윤곽의 양 끝점 → 내안각 / 외안각

결과는 사람이 LabelMe 로 검수·수정하는 것을 전제로 한 '사전 라벨'이다.

사용법:
    python scripts/auto_label.py              # 기존 JSON 은 건너뜀(검수 결과 보호)
    python scripts/auto_label.py --overwrite  # reviewed 플래그가 없는 JSON 만 다시 생성
"""
from __future__ import annotations

import argparse
import csv
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (IMAGE_FLAGS, IMG_DIR, LABELME_DIR, DATA_DIR, MODEL_PATH, SIDES,  # noqa: E402
                    imread, imwrite, list_raw_images, load_json, save_json)

# MediaPipe face mesh 인덱스
RING_A = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
RING_B = [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466]
IRIS_A = [468, 469, 470, 471, 472]
IRIS_B = [473, 474, 475, 476, 477]
CORNER_IDX = (0, 8)            # 링 내 눈꼬리 두 점의 위치
DET_MAX_SIDE = 1600
VARIANTS = ("none", "bottom", "replicate", "square")
DET_SCALES = (1.0, 0.85, 0.7, 0.55, 0.4)
FAST_SCALES, FAST_VARIANTS = (1.0, 0.7), ("none", "square")     # 빠른 검출: 4 회 중 3 회 합의 시 사용
NORM_EYE_W = 320.0             # 정규화 ROI 에서의 눈 폭(px)
SAM_CKPT = MODEL_PATH.parent / "sam_vit_h_4b8939.pth"          # 라벨 생성용 (정확, 사진당 수 초)
SAM_FAST_CKPT = MODEL_PATH.parent / "sam_vit_b_01ec64.pth"     # 판정용 (빠름, 검증: README 9.5)
PUPIL_EST_RATIO = 0.33         # 동공 경계가 안 보일 때 추정 반경 = 0.33 x 홍채 반경 (실내조명 아동 ~3.9mm)
PUPIL_MIN_CONTRAST = 12.0      # 동공 인정 기준: 홍채-동공 R채널 평균차
PUPIL_MIN_SEP = 1.2            # 동공 인정 기준: 평균차 / 표준편차
REFLEX_MAX_DIST = 0.75         # 주 각막반사: 동공 중심으로부터 최대 거리 (x 홍채 반경)
REFLEX_MAX_AREA = 0.03         # 주 각막반사: 최대 면적 (x 홍채 원 면적). 큰 창문 반사는 glint 로
IRIS_LR_TOL = 0.08            # 양안 홍채 반경 차이 허용치(8%). 초과 시 이탈한 눈을 반대 눈 반경으로 재적합


# ============================================================ MediaPipe 검출
def _pad(img, mode):
    h, w = img.shape[:2]
    gray = (128, 128, 128)
    if mode == "none":
        return img, (0, 0)
    if mode == "bottom":           # 얼굴 아래쪽이 잘린 근접 사진 보완
        t, b, lr = int(0.3 * h), int(1.5 * h), int(0.15 * w)
        return cv2.copyMakeBorder(img, t, b, lr, lr, cv2.BORDER_CONSTANT, value=gray), (t, lr)
    if mode == "replicate":
        t, b, lr = int(0.3 * h), int(1.2 * h), int(0.1 * w)
        return cv2.copyMakeBorder(img, t, b, lr, lr, cv2.BORDER_REPLICATE), (t, lr)
    if mode == "square":
        s = max(h, w)
        t, l = (s - h) // 2, (s - w) // 2
        return cv2.copyMakeBorder(img, t, s - h - t, l, s - w - l, cv2.BORDER_CONSTANT, value=gray), (t, l)
    raise ValueError(mode)


class FaceDetector:
    def __init__(self, model_path: Path):
        import mediapipe as mp
        from mediapipe.tasks.python import vision
        from mediapipe.tasks.python.core.base_options import BaseOptions
        self._mp = mp
        opts = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)), num_faces=1,
            min_face_detection_confidence=0.1, min_face_presence_confidence=0.1)
        self._lm = vision.FaceLandmarker.create_from_options(opts)

    def _run(self, bgr):
        rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        r = self._lm.detect(self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb))
        if not r.face_landmarks:
            return None
        return np.array([[p.x, p.y] for p in r.face_landmarks[0]], np.float64)

    def detect(self, img, fast=False):
        """원본 좌표계 478x2 랜드마크와 사용한 변형 이름 반환. 실패 시 (None, None).

        배율 x 패딩 변형 조합을 모두 시도하고 합의 결과를 사용한다 (20 회, 약 0.4 s).
        fast=True: 4 회(배율 1.0/0.7 x 패딩 none/square)만 돌려 3 회 이상 합의하면 바로 사용, 아니면 전체 시도.
        """
        if fast:
            r = self._detect(img, FAST_SCALES, FAST_VARIANTS)
            if r[0] is not None and r[2] >= 3:
                return r[:2]
        return self._detect(img, DET_SCALES, VARIANTS)[:2]

    def _detect(self, img, scales, variants):
        h, w = img.shape[:2]
        k0 = min(1.0, DET_MAX_SIDE / max(h, w))
        found = []
        for ks in scales:
            k = k0 * ks
            small = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else img
            for name in variants:
                padded, (top, left) = _pad(small, name)
                lms = self._run(padded)
                if lms is None or len(lms) < 478:
                    continue
                ph, pw = padded.shape[:2]
                pts = np.stack([(lms[:, 0] * pw - left) / k, (lms[:, 1] * ph - top) / k], 1)
                if _plausible(pts, w, h):
                    found.append((f"{name}@{ks:g}", pts))
        if not found:
            return None, None, 0
        # 변형들 사이의 합의: 두 홍채 중심이 서로 가까운(눈 사이 거리의 10% 이내) 결과가 가장 많은 것,
        # 동률이면 전체 중앙값에 가까운 것
        c = np.array([np.r_[pts[468], pts[473]] for _, pts in found])
        tol = 0.10 * np.median(np.linalg.norm(c[:, :2] - c[:, 2:], axis=1))
        d = np.maximum(np.linalg.norm(c[:, None, :2] - c[None, :, :2], axis=-1),
                       np.linalg.norm(c[:, None, 2:] - c[None, :, 2:], axis=-1))
        support = (d < tol).sum(1)
        med_d = np.abs(c - np.median(c, 0)).sum(1)
        i = int(np.lexsort((med_d, -support))[0])
        return found[i][1], f"{found[i][0]}(n={support[i]}/{len(found)})", int(support[i])


def _plausible(pts, w, h):
    rings = pts[RING_A + RING_B]
    if (rings[:, 0] < -0.02 * w).any() or (rings[:, 0] > 1.02 * w).any():
        return False
    if (rings[:, 1] < -0.02 * h).any() or (rings[:, 1] > 1.02 * h).any():
        return False
    return np.linalg.norm(pts[468] - pts[473]) > 0.12 * w


def split_eyes(pts):
    """랜드마크 → {OD: {...}, OS: {...}} (영상 왼쪽 눈 = OD)."""
    eyes = []
    irises = [pts[IRIS_A], pts[IRIS_B]]
    for ring_idx in (RING_A, RING_B):
        ring = pts[ring_idx]
        cen = ring.mean(0)
        iris = min(irises, key=lambda ir: np.linalg.norm(ir[0] - cen))
        eyes.append(dict(ring=ring, iris_c=iris[0],
                         iris_r=float(np.mean(np.linalg.norm(iris[1:] - iris[0], axis=1))),
                         corners=ring[list(CORNER_IDX)]))
    eyes.sort(key=lambda e: e["ring"][:, 0].mean())
    out = {}
    for side, e in zip(SIDES, eyes):
        a, b = sorted(e["corners"], key=lambda p: p[0])     # 왼쪽 점, 오른쪽 점
        # OD(영상 왼쪽 눈): 귀쪽=왼쪽, 코쪽=오른쪽 / OS: 반대
        e["lateral"], e["medial"] = (a, b) if side == "OD" else (b, a)
        out[side] = e
    return out


# ============================================================ 기하 유틸
def _ell(k):
    k = max(1, int(k)) | 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


def _disk(shape, c, r):
    m = np.zeros(shape, np.uint8)
    cv2.circle(m, (int(round(c[0])), int(round(c[1]))), max(1, int(round(r))), 1, -1)
    return m.astype(bool)


def _fill_holes(m):
    m = m.astype(np.uint8)
    h, w = m.shape
    ff = m.copy()
    pad = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(ff, pad, (0, 0), 1)
    return (m | (1 - ff)).astype(bool)


def _component_at(m, pt):
    n, lab = cv2.connectedComponents(m.astype(np.uint8))
    x = int(np.clip(round(pt[0]), 0, m.shape[1] - 1))
    y = int(np.clip(round(pt[1]), 0, m.shape[0] - 1))
    if lab[y, x] > 0:
        return lab == lab[y, x]
    if n <= 1:
        return m.astype(bool)
    areas = np.bincount(lab.ravel())[1:]
    return lab == (1 + int(np.argmax(areas)))


def _iou(a, b):
    u = (a | b).sum()
    return (a & b).sum() / u if u else 0.0


def _smooth1d(a, sigma, axis):
    if sigma <= 0:
        return a
    r = int(3 * sigma + 0.5)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    pad = [(0, 0)] * a.ndim
    pad[axis] = (r, r)
    ap = np.pad(a, pad, mode="edge")
    return np.apply_along_axis(lambda v: np.convolve(v, k, mode="valid"), axis, ap)


# ============================================================ 반사광
def specular_mask(roi, region, th_top=35, th_v=140):
    v = roi.max(2)
    bg = cv2.medianBlur(v, int(NORM_EYE_W * 0.08) | 1)
    top = v.astype(np.int16) - bg.astype(np.int16)
    return (top > th_top) & (v > th_v) & region, top


# ============================================================ 안검열(GrabCut)
def refine_eye_mask(roi, ring, iris_c, iris_r):
    h, w = roi.shape[:2]
    poly = np.zeros((h, w), np.uint8)
    cv2.fillPoly(poly, [np.round(ring).astype(np.int32)], 1)
    eye_h = max(8.0, ring[:, 1].max() - ring[:, 1].min())
    outer = cv2.dilate(poly, _ell(2 * max(5, 0.45 * eye_h) + 1))
    inner = cv2.erode(poly, _ell(2 * max(2, 0.22 * eye_h) + 1))
    gc = np.full((h, w), cv2.GC_BGD, np.uint8)
    gc[outer > 0] = cv2.GC_PR_BGD
    gc[poly > 0] = cv2.GC_PR_FGD
    gc[inner > 0] = cv2.GC_FGD
    gc[_disk((h, w), iris_c, 0.45 * iris_r) & (poly > 0)] = cv2.GC_FGD
    bgd, fgd = np.zeros((1, 65)), np.zeros((1, 65))
    try:
        cv2.grabCut(roi, gc, None, bgd, fgd, 6, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return poly.astype(bool), "mediapipe"
    fg = ((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, _ell(5))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, _ell(9))
    fg = _fill_holes(_component_at(fg, iris_c))
    pb = poly.astype(bool)
    ratio = fg.sum() / max(1, pb.sum())
    if not (0.6 <= ratio <= 1.6) or _iou(fg, pb) < 0.55:
        return pb, "mediapipe"
    return fg, "grabcut"


# ============================================================ 원 탐색(Daugman)
def circle_search(chan, valid, c0, c_range, r_lo, r_hi, thetas, min_frac=0.25,
                  n_c=13, n_r=48, sign=1.0):
    """적분-미분 연산자: 원 둘레 평균밝기의 반경 미분이 최대인 (cx, cy, r).

    valid 밖의 표본은 평균에서 제외하므로 눈꺼풀·반사광에 가려진 부분은 무시된다.
    sign=+1: 안쪽이 어둡고 바깥이 밝은 경계(홍채→흰자위, 동공→홍채).
    """
    chan = chan.astype(np.float32)
    valid = valid.astype(np.float32)
    cos, sin = np.cos(thetas)[None, None, :], np.sin(thetas)[None, None, :]
    best = None
    cx, cy, cr = float(c0[0]), float(c0[1]), float(c_range)
    lo, hi = float(r_lo), float(r_hi)
    for stage in range(3):
        offs = np.linspace(-cr, cr, n_c)
        gx, gy = np.meshgrid(cx + offs, cy + offs)
        cen = np.stack([gx.ravel(), gy.ravel()], 1)
        rs = np.linspace(lo, hi, n_r)
        X = (cen[:, 0, None, None] + rs[None, :, None] * cos).astype(np.float32)
        Y = (cen[:, 1, None, None] + rs[None, :, None] * sin).astype(np.float32)
        nc, nr, nt = X.shape
        Xf, Yf = X.reshape(nc * nr, nt), Y.reshape(nc * nr, nt)
        vals = cv2.remap(chan, Xf, Yf, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        wv = cv2.remap(valid, Xf, Yf, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        vals, wv = vals.reshape(nc, nr, nt), wv.reshape(nc, nr, nt)
        frac = wv.mean(-1)
        prof = (vals * wv).sum(-1) / np.maximum(wv.sum(-1), 1e-6)
        dr = rs[1] - rs[0]
        d = np.gradient(_smooth1d(prof, 1.2, axis=1), dr, axis=1) * sign
        # 반경 r 에서 바깥(r+)과 안쪽(r-) 모두 충분히 보이는 경우만 인정
        ok = frac > min_frac
        okn = np.roll(ok, -2, axis=1) & np.roll(ok, 2, axis=1)
        okn[:, :2] = okn[:, -2:] = False
        score = np.where(okn, d, -np.inf)
        i = np.unravel_index(int(np.argmax(score)), score.shape)
        if not np.isfinite(score[i]):
            return None
        best = (cen[i[0], 0], cen[i[0], 1], rs[i[1]], float(score[i]))
        # 다음 단계: 주변을 더 촘촘하게
        cx, cy = best[0], best[1]
        cr = max(0.5, 2.0 * cr / (n_c - 1))
        span = (hi - lo) / (n_r - 1) * 4
        lo, hi = max(r_lo, best[2] - span), min(r_hi, best[2] + span)
    return best


def sector_angles(deg_ranges, n=96):
    th = np.deg2rad(np.linspace(0, 360, n, endpoint=False))
    keep = np.zeros_like(th, bool)
    for a, b in deg_ranges:
        d = np.rad2deg(th)
        keep |= ((d - a) % 360) <= ((b - a) % 360)
    return th[keep]


def annulus_stats(chan, valid, c, r_in, r_out):
    h, w = chan.shape
    yy, xx = np.mgrid[0:h, 0:w]
    rr = np.hypot(xx - c[0], yy - c[1])
    m = (rr >= r_in) & (rr < r_out) & valid
    if m.sum() < 5:
        return np.nan, np.nan, 0
    v = chan[m].astype(np.float32)
    return float(v.mean()), float(v.std()), int(m.sum())


# ============================================================ SAM
def _HalfEncoder(enc):
    import torch

    class HalfEncoder(torch.nn.Module):
        def __init__(self, e):
            super().__init__()
            self.e = e.half()
            self.img_size = e.img_size

        def forward(self, x):
            return self.e(x.half()).float()
    return HalfEncoder(enc)


class SamSegmenter:
    """Segment Anything(ViT) 프롬프트 분할. 후보 3개 중 2개 이상이 동의한 픽셀만 사용(다수결)."""

    def __init__(self, ckpt: Path, model_type: str | None = None, fp16: bool = True):
        import torch
        from segment_anything import SamPredictor, sam_model_registry
        self._torch = torch
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = dev
        if model_type is None:      # 파일명으로 판단: sam_vit_h_*.pth / sam_vit_l_*.pth / sam_vit_b_*.pth
            model_type = next((k for k in ("vit_h", "vit_l", "vit_b") if k in Path(ckpt).name), "vit_h")
        self.model_type = model_type
        model = sam_model_registry[model_type](checkpoint=str(ckpt)).to(dev).eval()
        # 영상 인코더 정밀도: ViT-B 는 순수 fp16 (특징 코사인 1.0000, 2배 빠름).
        # ViT-H 는 순수 fp16 에서 특징이 깨지므로(코사인 −0.22) autocast 혼합정밀도만 사용 (코사인 1.0000, 3배 빠름).
        self.autocast = False
        if fp16 and dev == "cuda":
            if model_type == "vit_b":
                model.image_encoder = _HalfEncoder(model.image_encoder)
            else:
                self.autocast = True
        self.pred = SamPredictor(model)
        self._cache = {}        # 같은 ROI 재인코딩 방지 (양안 반경 보정 때 같은 눈을 다시 분할함)

    def set_image(self, bgr):
        import hashlib
        key = (bgr.shape, hashlib.md5(np.ascontiguousarray(bgr).data).hexdigest())
        if key in self._cache:
            p = self.pred
            p.features, p.original_size, p.input_size = self._cache[key]
            p.is_image_set = True
            return
        with self._torch.inference_mode(), self._torch.autocast("cuda", dtype=self._torch.float16, enabled=self.autocast):
            self.pred.set_image(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        self.pred.features = self.pred.features.float()
        if len(self._cache) >= 4:
            self._cache.pop(next(iter(self._cache)))
        self._cache[key] = (self.pred.features, self.pred.original_size, self.pred.input_size)

    def vote(self, pos, neg, box, sigma=2.0):
        """후보 3개의 로짓을 점수 가중 평균 → 가우시안 평활 → 0 기준 이진화 (경계 톱니 제거)."""
        P = np.array(list(pos) + list(neg), np.float32)
        L = np.array([1] * len(pos) + [0] * len(neg))
        with self._torch.inference_mode():
            logits, scores, _ = self.pred.predict(point_coords=P, point_labels=L, box=np.asarray(box, np.float32),
                                                  multimask_output=True, return_logits=True)
        w = np.clip(scores, 1e-3, None)
        avg = np.tensordot(w / w.sum(), np.clip(logits, -20, 20), axes=1).astype(np.float32)
        avg = cv2.GaussianBlur(avg, (0, 0), sigma)
        return avg > 0, scores


def _clean_mask(m, seed, open_k=3, close_k=5):
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, _ell(open_k))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, _ell(close_k))
    if not m.any():
        return None
    return _fill_holes(_component_at(m, seed))


def _band_refine(roi, mask, band=6, seed=None):
    """SAM 경계 ±band px 띠 안에서만 GrabCut(색상 GMM + 평활 항)으로 재판정 후 경계 평활화.

    그늘진 아래 눈꺼풀처럼 SAM 이 피부를 일부 포함하는 톱니 경계를 정리한다.
    """
    m = mask.astype(np.uint8)
    inner = cv2.erode(m, _ell(2 * band + 1))
    outer = cv2.dilate(m, _ell(2 * band + 1))
    gc = np.full(m.shape, cv2.GC_BGD, np.uint8)
    gc[outer > 0] = cv2.GC_PR_BGD
    gc[m > 0] = cv2.GC_PR_FGD
    gc[inner > 0] = cv2.GC_FGD
    if (gc == cv2.GC_FGD).sum() < 50:
        return mask
    bgd, fgd = np.zeros((1, 65)), np.zeros((1, 65))
    yy, xx = np.nonzero(outer)              # 띠 주변만 잘라서 GrabCut (전체 ROI 대비 3–4배 빠름)
    pad = 3 * band
    y0, y1 = max(0, yy.min() - pad), min(m.shape[0], yy.max() + pad + 1)
    x0, x1 = max(0, xx.min() - pad), min(m.shape[1], xx.max() + pad + 1)
    sub = gc[y0:y1, x0:x1].copy()
    try:
        cv2.grabCut(np.ascontiguousarray(roi[y0:y1, x0:x1]), sub, None, bgd, fgd, 4, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return mask
    gc[y0:y1, x0:x1] = sub
    fg = ((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)).astype(np.float32)
    fg = cv2.GaussianBlur(fg, (0, 0), 2.0) > 0.5
    out = _clean_mask(fg, seed if seed is not None else np.argwhere(inner)[0][::-1])
    if out is None or out.sum() < 0.75 * mask.sum():
        return mask
    return out


def _sclera_points(c, r, lat, med):
    """홍채 가장자리와 안각 사이 흰자위 위 점(코쪽/귀쪽). 흰자위가 좁으면 생략."""
    pts = []
    for P in (lat, med):
        d = np.linalg.norm(P - c)
        gap = d - r
        if gap > 0.35 * r:
            pts.append(c + (P - c) / d * (r + 0.4 * gap))
    return pts


def _sam_eye(sam, shape, c, r, lat, med, sclera_pts, ring):
    h, w = shape
    # 안검열: 양성 = 홍채 중심 + 흰자위, 음성 = 위/아래 눈꺼풀 피부 + 양 눈꼬리 바깥 피부
    neg = [c + [0, -1.7 * r], c + [0, 1.6 * r],
           c + [-1.1 * r, 1.45 * r], c + [1.1 * r, 1.45 * r],     # 아래 눈꺼풀 피부
           c + [-1.0 * r, -1.6 * r], c + [1.0 * r, -1.6 * r]]     # 위 눈꺼풀 피부
    for P in (lat, med):
        d = max(1e-6, np.linalg.norm(P - c))
        neg.append(P + (P - c) / d * 0.5 * r)                    # 눈꼬리 바깥 피부
        q = P + (c - P) / d * 0.6 * r                             # 눈꼬리 안쪽 0.6r 지점의
        neg += [q + [0, -0.9 * r], q + [0, 0.8 * r]]              #   위·아래 눈꺼풀 피부
    neg = [np.clip(p, [0, 0], [w - 1, h - 1]) for p in neg]
    box = [min(lat[0], med[0]) - 0.6 * r, c[1] - 1.45 * r, max(lat[0], med[0]) + 0.6 * r, c[1] + 1.35 * r]
    m, _ = sam.vote([c] + sclera_pts, neg, box)
    eye = _clean_mask(m, c)
    if eye is None:
        return None
    ring_area = max(1.0, cv2.contourArea(ring.astype(np.float32)))
    ratio = eye.sum() / ring_area
    if not (0.4 <= ratio <= 2.6):
        return None
    return eye


def _dark_center(gray, eye_er, c, r):
    """안검열 안에서 가장 어두운 덩어리(홍채) 중심. MediaPipe 홍채 위치가 틀렸을 때 프롬프트 보정용."""
    if eye_er.sum() < 30:
        return c, False
    dark = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), max(2.0, 0.3 * r))
    cand = np.where(eye_er, dark, np.inf)
    y, x = np.unravel_index(int(np.argmin(cand)), cand.shape)
    cy, cx = int(np.clip(round(c[1]), 0, gray.shape[0] - 1)), int(np.clip(round(c[0]), 0, gray.shape[1] - 1))
    inside = eye_er[cy, cx]
    dmin, p90 = dark[y, x], np.percentile(dark[eye_er], 90)
    # MediaPipe 점이 안검열 밖이거나, 밝기가 홍채(어두움)보다 흰자위(밝음)에 가까울 때만 이동
    if (not inside) or dark[cy, cx] > dmin + 0.5 * (p90 - dmin):
        return np.array([x, y], np.float64), True
    return c, False


def _sam_iris(sam, eye, c, r, sclera_pts):
    h, w = eye.shape
    # 보이는 홍채: 양성 = 홍채 중심, 음성 = 흰자위
    ineg = list(sclera_pts)
    if not ineg:      # 흰자위 점이 없으면 홍채 원 바로 바깥(안검열 안쪽)에서 찾음
        for dx in (-1.35 * r, 1.35 * r):
            q = c + [dx, 0]
            if 0 <= q[0] < w and eye[int(round(q[1])), int(round(q[0]))]:
                ineg.append(q)
    m, _ = sam.vote([c], ineg, [c[0] - 1.25 * r, c[1] - 1.25 * r, c[0] + 1.25 * r, c[1] + 1.25 * r])
    iris = _clean_mask(m & eye, c, open_k=3, close_k=7)
    if iris is not None:
        ia = iris.sum() / (np.pi * r ** 2)
        if not (0.15 <= ia <= 1.6):
            iris = None
    return iris


def _fit_iris_iou(iris_vis, eye, c0, r0, lam_r=0.06, lam_c=0.02, r_fixed=None):
    """(원 ∩ 안검열) 과 SAM '보이는 홍채' 마스크의 IoU 가 최대인 원 탐색.

    가늘게 뜬 눈(위·아래가 눈꺼풀에 가려짐)에서도 좌우 경계 모양과 면적을 함께 쓰므로 안정적이다.
    MediaPipe 홍채 크기/위치를 약한 사전값으로 사용해 모호성을 줄인다.
    """
    ys0, xs0 = np.nonzero(eye)
    if len(xs0) < 50:
        return None
    step = max(1, int(np.sqrt(len(xs0) / 6000.0)) ** 2)
    xs, ys = xs0[::step].astype(np.float32), ys0[::step].astype(np.float32)
    v = iris_vis[ys.astype(int), xs.astype(int)]
    if v.sum() < 30:
        return None
    k = max(1, len(xs) // 1500)          # 거친 탐색은 표본 1/4 정도로 (속도 4배, 결과는 정밀 단계에서 결정)
    pts = {False: (xs, ys, v), True: (xs[::k], ys[::k], v[::k])}
    iy, ix = np.nonzero(iris_vis)
    base = np.array([(ix.min() + ix.max()) / 2.0, c0[1]])
    base = 0.5 * (base + np.asarray(c0))

    def run(cxs, cys, rs, coarse=False):
        px, py, pv = pts[coarse]
        CX, CY, R = [a.ravel().astype(np.float32) for a in np.meshgrid(cxs, cys, rs, indexing="ij")]
        best = (-np.inf, None)
        for s in range(0, len(CX), 512):
            cx, cy, r = CX[s:s + 512, None], CY[s:s + 512, None], R[s:s + 512, None]
            D = (px[None] - cx) ** 2 + (py[None] - cy) ** 2 < r ** 2
            inter = np.count_nonzero(D & pv[None], axis=1)
            union = np.count_nonzero(D | pv[None], axis=1)
            iou = inter / np.maximum(union, 1)
            prior = lam_r * ((r[:, 0] / r0 - 1) / 0.25) ** 2 + \
                lam_c * (np.hypot(cx[:, 0] - c0[0], cy[:, 0] - c0[1]) / (0.5 * r0)) ** 2
            sc = iou - prior
            k = int(np.argmax(sc))
            if sc[k] > best[0]:
                best = (float(sc[k]), (float(cx[k, 0]), float(cy[k, 0]), float(r[k, 0]), float(iou[k])))
        return best[1]

    if r_fixed is not None:          # 반대 눈 반경으로 고정(±4%)
        r0, rs1, lam_r = r_fixed, np.linspace(0.96, 1.04, 5) * r_fixed, 0.0
    else:
        rs1 = np.linspace(0.75, 1.3, 12) * r0
    b = run(base[0] + np.linspace(-0.5, 0.5, 21) * r0, base[1] + np.linspace(-0.5, 0.5, 21) * r0, rs1, coarse=True)
    for half, n in ((0.06, 7), (0.02, 5)):      # 정밀 단계 2회 (격자 0.02r → 0.01r)
        rs2 = b[2] + np.linspace(-half, half, n) * r0 if r_fixed is None else rs1
        b = run(b[0] + np.linspace(-half, half, n) * r0, b[1] + np.linspace(-half, half, n) * r0, rs2)
    return np.array(b[:2]), b[2], b[3]


# ============================================================ 눈 1개 처리
def _fit_limbus_roi(iris_vis, eye_m, med, lat, r_fixed=None):
    """보이는 홍채 마스크 윤곽 → 가린 윤부를 복원한 원 (limbus.fit_limbus, jongmin). 실패하면 None.

    fit_limbus 는 위·아래 눈꺼풀 가림만 모형화한다. 홍채 좌우 끝이 안검열 경계(눈구석)에 닿아 잘린 눈은
    잘린 선을 윤부로 잡아 중심이 밀리므로 None → 가림을 직접 다루는 _fit_iris_iou 로 넘긴다.
    """
    from limbus import fit_limbus
    big = cv2.resize(iris_vis.astype(np.float32), None, fx=4, fy=4, interpolation=cv2.INTER_LINEAR)
    cnts = cv2.findContours((big > 0.5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[-2]
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)[:, 0].astype(np.float64)
    if len(c) < 40:
        return None
    c = (c + 0.5) / 4 - 0.5
    u = (med - lat) / max(1e-6, np.linalg.norm(med - lat))
    rot = np.array([u, [-u[1], u[0]]])                  # 사진 좌표 → 눈꼬리 축 좌표 (fit_limbus 는 x = 눈 축 가정)
    q = c @ rot.T
    em = eye_m.astype(np.uint8)
    rim = cv2.dilate(em - cv2.erode(em, _ell(3)), _ell(5)).astype(bool)
    ix = np.clip(np.round(c).astype(int), 0, [em.shape[1] - 1, em.shape[0] - 1])
    on_rim = rim[ix[:, 1], ix[:, 0]]
    w = np.ptp(q[:, 0])
    for end in (q[:, 0] < q[:, 0].min() + 0.08 * w, q[:, 0] > q[:, 0].max() - 0.08 * w):
        if on_rim[end].mean() > 0.5:
            return None
    f = fit_limbus(q, radius=r_fixed)
    if f.get("status") != "ok":
        return None
    return np.asarray(f["center"]) @ rot, float(f["radii"][0])


def label_eye(img, eye, side, sam=None, debug=None, r_fixed=None):
    """r_fixed: 홍채 반경을 이 값(원본 px)으로 고정(양안 크기 일치 보정용)."""
    H, W = img.shape[:2]
    ew = float(np.linalg.norm(eye["medial"] - eye["lateral"]))
    ring = eye["ring"]
    cx, cy = ring.mean(0)
    x0 = int(max(0, np.floor(ring[:, 0].min() - 0.35 * ew)))
    x1 = int(min(W, np.ceil(ring[:, 0].max() + 0.35 * ew)))
    y0 = int(max(0, np.floor(cy - 0.55 * ew)))
    y1 = int(min(H, np.ceil(cy + 0.55 * ew)))
    crop = img[y0:y1, x0:x1]
    s = NORM_EYE_W / ew
    nw, nh = max(8, int(round(crop.shape[1] * s))), max(8, int(round(crop.shape[0] * s)))
    sx, sy = nw / crop.shape[1], nh / crop.shape[0]
    roi = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)

    def to_roi(p):
        p = np.asarray(p, np.float64)
        return np.stack([(p[..., 0] - x0 + 0.5) * sx - 0.5, (p[..., 1] - y0 + 0.5) * sy - 0.5], -1)

    def from_roi(p):
        p = np.asarray(p, np.float64)
        return np.stack([(p[..., 0] + 0.5) / sx - 0.5 + x0, (p[..., 1] + 0.5) / sy - 0.5 + y0], -1)

    ring_r = to_roi(ring)
    ic_mp = to_roi(eye["iris_c"])
    ir_mp = eye["iris_r"] * (sx + sy) / 2
    lat_r, med_r = to_roi(eye["lateral"]), to_roi(eye["medial"])
    shape = roi.shape[:2]
    meta = {}

    # --- 반사광 제거 영상
    near_eye = cv2.dilate(_fill_poly(shape, ring_r), _ell(15)).astype(bool)
    spec, _ = specular_mask(roi, near_eye, th_top=30, th_v=120)
    spec_d = cv2.dilate(spec.astype(np.uint8), _ell(5)).astype(bool)
    clean = cv2.inpaint(roi, spec_d.astype(np.uint8), 5, cv2.INPAINT_TELEA) if spec_d.any() else roi.copy()
    gray = cv2.GaussianBlur(cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY), (0, 0), 1.5)
    th_iris = sector_angles([(-55, 55), (125, 235)])

    # --- 안검열: SAM (없으면 GrabCut)
    eye_m, iris_vis = None, None
    sclera_pts = _sclera_points(ic_mp, ir_mp, lat_r, med_r)
    if sam is not None and hasattr(sam, "segment_roi"):      # 학습한 눈 분할 모델(periseg.PeriSegmenter)
        pe, pi = sam.segment_roi(roi)
        eye_m = _clean_mask(pe, ic_mp)
        if eye_m is not None:
            iris_vis = _clean_mask(pi & eye_m, ic_mp, open_k=3, close_k=7)
            meta["eye_source"] = "periseg"
    elif sam is not None:
        sam.set_image(roi)
        eye_m = _sam_eye(sam, shape, ic_mp, ir_mp, lat_r, med_r, sclera_pts, ring_r)
        if eye_m is not None:
            eye_m = _band_refine(clean, eye_m, seed=ic_mp)
            meta["eye_source"] = "sam+band"
    if eye_m is None:
        eye_m, meta["eye_source"] = refine_eye_mask(clean, ring_r, ic_mp, ir_mp)
    eye_er = cv2.erode(eye_m.astype(np.uint8), _ell(5)).astype(bool)

    # --- 홍채 프롬프트 위치 보정 (MediaPipe 홍채가 흰자위/눈꺼풀 위에 찍힌 경우)
    ic0, moved = _dark_center(gray, eye_er, ic_mp, ir_mp)
    if moved:
        meta["iris_prompt"] = "dark_blob"
        sclera_pts = _sclera_points(ic0, ir_mp, lat_r, med_r)
    r_fix = None if r_fixed is None else r_fixed * (sx + sy) / 2
    if iris_vis is None and sam is not None and meta["eye_source"].startswith("sam"):
        iris_vis = _sam_iris(sam, eye_m, ic0, ir_mp, sclera_pts)

    # --- 홍채 원(각막윤부)
    ic, ir = None, None
    if iris_vis is not None and getattr(sam, "limbus", False):
        lf = _fit_limbus_roi(iris_vis, eye_m, med_r, lat_r, r_fix)
        if lf is not None:
            ic, ir = lf
            meta["iris_source"] = "periseg+limbus"
    if ic is None and iris_vis is not None:
        fit = _fit_iris_iou(iris_vis, eye_m, ic0, ir_mp, r_fixed=r_fix)
        if fit is not None and fit[2] >= 0.75:
            ic, ir = fit[0], fit[1]
            meta["iris_fit_iou"] = round(fit[2], 3)
            # 영상 경계(밝기 계단)로 미세 보정: 중심 ±6%, 반경 ±8% (고정 시 ±3%)
            dr = 0.03 if r_fix is not None else 0.08
            ref = circle_search(gray, eye_er & ~spec_d, ic, 0.06 * ir, (1 - dr) * ir, (1 + dr) * ir, th_iris,
                                n_c=9, n_r=25)
            if ref is not None and np.linalg.norm(np.array(ref[:2]) - ic) < 0.08 * ir:
                ic, ir = np.array(ref[:2]), float(ref[2])
                meta["iris_source"] = "sam_iou+daugman"
            else:
                meta["iris_source"] = "sam_iou"
        elif fit is not None:
            meta["iris_fit_iou"] = round(fit[2], 3)
    if ic is None:
        if r_fix is not None:
            r_lo, r_hi = 0.96 * r_fix, 1.04 * r_fix
        else:
            r_lo = max(0.70 * ir_mp, 0.14 * NORM_EYE_W)
            r_hi = min(1.35 * ir_mp, 0.33 * NORM_EYE_W)
            if r_lo >= r_hi:
                r_lo, r_hi = 0.14 * NORM_EYE_W, 0.33 * NORM_EYE_W
        best = circle_search(gray, eye_er & ~spec_d, ic0, 0.35 * ir_mp, r_lo, r_hi, th_iris)
        if best is None:
            ic, ir, meta["iris_source"] = ic0, (r_fix or ir_mp), "mediapipe"
        else:
            ic, ir, meta["iris_source"] = np.array(best[:2]), float(best[2]), "daugman"
    if r_fix is not None:
        meta["iris_radius_fixed"] = True

    # --- 동공 (R 채널: 갈색 홍채와 동공 대비가 가장 큼). 대비가 약하면 동심원 추정
    red = cv2.GaussianBlur(clean[:, :, 2], (0, 0), 1.0)
    pv = eye_er & _disk(shape, ic, 0.90 * ir) & ~spec_d
    pbest = circle_search(red, pv, ic, 0.12 * ir, 0.20 * ir, 0.50 * ir,
                          np.deg2rad(np.linspace(0, 360, 72, endpoint=False)), min_frac=0.4)
    pupil_est = True
    pc, pr = ic.copy(), PUPIL_EST_RATIO * ir
    if pbest is not None:
        pc_c, pr_c = np.array(pbest[:2]), pbest[2]
        m_in, sd_in, n_in = annulus_stats(red, pv, pc_c, 0, 0.8 * pr_c)
        m_out, sd_out, n_out = annulus_stats(red, pv, pc_c, 1.2 * pr_c, 0.88 * ir)
        contrast = m_out - m_in
        sep = contrast / max(1.0, np.sqrt((sd_in ** 2 + sd_out ** 2) / 2)) if np.isfinite(contrast) else np.nan
        meta["pupil_contrast"] = round(float(contrast), 2) if np.isfinite(contrast) else None
        meta["pupil_separation"] = round(float(sep), 2) if np.isfinite(sep) else None
        edge_hit = pr_c <= 0.205 * ir or pr_c >= 0.495 * ir
        pdisk = _disk(shape, pc_c, pr_c)
        vis_frac = (pdisk & eye_m).sum() / max(1, pdisk.sum())   # 눈꺼풀 그늘 오검출 방지
        meta["pupil_visible_frac"] = round(float(vis_frac), 3)
        if (np.isfinite(sep) and contrast >= PUPIL_MIN_CONTRAST and sep >= PUPIL_MIN_SEP
                and n_in > 30 and n_out > 30 and not edge_hit and vis_frac >= 0.75):
            pc, pr, pupil_est = pc_c, pr_c, False
    meta["pupil_estimated"] = pupil_est

    # --- 각막반사
    cornea = _disk(shape, ic, 1.02 * ir) & cv2.dilate(eye_m.astype(np.uint8), _ell(5)).astype(bool)
    rmask, top = specular_mask(roi, cornea, th_top=40, th_v=130)
    reflex, glints = _reflex_components(rmask, top, pc, ir)

    # --- 안각: 안검열 윤곽에서 눈꼬리 축 방향 양 끝점
    cnts, _ = cv2.findContours(eye_m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cnt = max(cnts, key=cv2.contourArea)[:, 0, :].astype(np.float64)
    u = (med_r - lat_r) / max(1e-6, np.linalg.norm(med_r - lat_r))
    proj = cnt @ u
    lat_pt, med_pt = cnt[int(np.argmin(proj))], cnt[int(np.argmax(proj))]
    poly = cv2.approxPolyDP(cnt.astype(np.float32).reshape(-1, 1, 2), 1.0, True)[:, 0, :]

    if debug is not None:
        debug.update(roi=roi, eye_m=eye_m, iris_vis=iris_vis, ic=ic, ir=ir, pc=pc, pr=pr, ic_mp=ic_mp,
                     ir_mp=ir_mp, sclera_pts=sclera_pts, lat=lat_r, med=med_r, ring=ring_r)
    scale = 2.0 / (sx + sy)
    out = dict(
        eye=from_roi(poly),
        iris=(from_roi(ic), ir * scale),
        pupil=(from_roi(pc), pr * scale),
        reflex=[from_roi(p) for p in reflex],
        glint=[from_roi(p) for p in glints],
        medial_canthus=from_roi(med_pt),
        lateral_canthus=from_roi(lat_pt),
        meta=meta,
    )
    return out


def harmonize_iris(img, raw_eyes, eyes, sam, iid=""):
    """양안 홍채 크기 일치 제약 (실제 HVID 좌우차 ~0.1mm, 정면 사진에서는 픽셀 반경도 거의 같음).

    반경 차이가 IRIS_LR_TOL 을 넘으면 MediaPipe 반경에서 더 많이 벗어난 눈을 반대 눈 반경으로 재적합한다.
    """
    if len(eyes) != 2:
        return
    r = {s: eyes[s]["iris"][1] for s in eyes}
    if abs(r["OD"] / r["OS"] - 1) <= IRIS_LR_TOL:
        return
    dev = {s: abs(np.log(r[s] / raw_eyes[s]["iris_r"])) for s in eyes}
    bad = max(dev, key=dev.get)
    good = "OS" if bad == "OD" else "OD"
    try:
        eyes[bad] = label_eye(img, raw_eyes[bad], bad, sam, r_fixed=r[good])
        eyes[bad]["meta"]["iris_radius_from"] = good
        print(f"  [양안보정] {iid} {bad}: r {r[bad]:.1f} → {eyes[bad]['iris'][1]:.1f} ({good} r={r[good]:.1f})")
    except Exception as ex:  # noqa: BLE001
        print(f"[WARN] {iid} {bad} 양안 보정 실패: {ex}")


def _fill_poly(shape, pts):
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [np.round(pts).astype(np.int32)], 1)
    return m


def _reflex_components(mask, top, pupil_c, iris_r):
    n, lab, stats, cents = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    iris_area = np.pi * iris_r ** 2
    cands = []
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < 2 or area > 0.25 * iris_area:
            continue
        comp = lab == i
        peak = float(top[comp].mean())
        d = float(np.linalg.norm(cents[i] - pupil_c))
        cnts, _ = cv2.findContours(comp.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c = max(cnts, key=cv2.contourArea)
        per = max(1.0, cv2.arcLength(c, True))
        compact = min(1.0, 4 * np.pi * area / per ** 2 * 1.5)
        score = peak * compact / (1 + (d / (0.6 * iris_r)) ** 2)
        # 주 각막반사 후보: 동공 중심에서 0.75r 이내 + 작고(홍채 면적 3% 이하) 밀집된 점
        primary_ok = d <= REFLEX_MAX_DIST * iris_r and area <= REFLEX_MAX_AREA * iris_area and compact >= 0.5
        cands.append((score, primary_ok, _comp_polygon(comp, cents[i], area)))
    cands.sort(key=lambda t: -t[0])
    prim = next((k for k, c in enumerate(cands) if c[1]), None)
    if prim is None:
        return [], [p for _, _, p in cands]
    return [cands[prim][2]], [p for k, (_, _, p) in enumerate(cands) if k != prim]


def _comp_polygon(comp, cent, area):
    m = cv2.dilate(comp.astype(np.uint8), _ell(3))
    if area >= 12:
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c = max(cnts, key=cv2.contourArea).astype(np.float32)
        p = cv2.approxPolyDP(c, 0.7, True)[:, 0, :].astype(np.float64)
        if len(p) >= 3:
            return p
    r = np.sqrt(area / np.pi) + 1.0
    t = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    return np.stack([cent[0] + r * np.cos(t), cent[1] + r * np.sin(t)], 1)


# ============================================================ LabelMe 출력
def _shape(label, pts, shape_type, description=""):
    return dict(label=label, points=[[round(float(x), 2), round(float(y), 2)] for x, y in pts],
                group_id=None, description=description, shape_type=shape_type, flags={}, mask=None)


def build_labelme(image_id, w, h, eyes, flags, auto_meta):
    shapes = []
    for side in SIDES:
        e = eyes.get(side)
        if e is None:
            continue
        shapes.append(_shape(f"eye_{side}", e["eye"], "polygon", "auto"))
        (c, r) = e["iris"]
        shapes.append(_shape(f"iris_{side}", [c, (c[0] + r, c[1])], "circle", "auto"))
        (c, r) = e["pupil"]
        shapes.append(_shape(f"pupil_{side}", [c, (c[0] + r, c[1])], "circle",
                             "auto:estimated" if e["meta"]["pupil_estimated"] else "auto"))
        for p in e["reflex"]:
            shapes.append(_shape(f"reflex_{side}", p, "polygon", "auto"))
        for p in e["glint"]:
            shapes.append(_shape(f"glint_{side}", p, "polygon", "auto"))
        shapes.append(_shape(f"medial_canthus_{side}", [e["medial_canthus"]], "point", "auto"))
        shapes.append(_shape(f"lateral_canthus_{side}", [e["lateral_canthus"]], "point", "auto"))
    try:
        from labelme import __version__ as lm_ver
    except Exception:  # noqa: BLE001
        lm_ver = "5.5.0"
    return dict(version=lm_ver, flags=flags, shapes=shapes, imagePath=f"../images/{image_id}.jpg",
                imageData=None, imageHeight=h, imageWidth=w, auto_label=auto_meta)


# ============================================================ main
def copy_image(src: Path, dst: Path):
    """원본 바이트 그대로 복사. EXIF 회전이 있는 경우만 회전 적용 후 재저장."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as im:
        ori = im.getexif().get(0x0112, 1)
    if ori in (None, 1):
        if not dst.exists() or dst.stat().st_size != src.stat().st_size:
            shutil.copy2(src, dst)
    else:
        imwrite(dst, imread(src), [cv2.IMWRITE_JPEG_QUALITY, 97])  # cv2 는 EXIF 회전을 적용해 디코딩


def label_image(img, det, sam, image_id, flags=None, verbose=True, fast_detect=False):
    """사진 1장 → LabelMe dict (자동 사전라벨). 얼굴/눈 검출 실패 시 shapes 가 빈 dict."""
    h, w = img.shape[:2]
    pts, variant = det.detect(img, fast=fast_detect)
    fl = {k: False for k in IMAGE_FLAGS}
    fl.update(flags or {})
    fl["reviewed"] = False
    auto_meta = {"detector": "mediapipe_face_landmarker", "variant": variant, "eyes": {}}
    eyes = {}
    if pts is None:
        if verbose:
            print(f"[FAIL] {image_id}: 얼굴/눈 검출 실패 - LabelMe 로 수동 라벨링 필요")
    else:
        raw_eyes = split_eyes(pts)
        for side, e in raw_eyes.items():
            try:
                eyes[side] = label_eye(img, e, side, sam)
            except Exception as ex:  # noqa: BLE001
                print(f"[WARN] {image_id} {side}: {ex}")
        harmonize_iris(img, raw_eyes, eyes, sam, image_id)
        for side in eyes:
            auto_meta["eyes"][side] = eyes[side]["meta"]
        if verbose:
            print(f"[OK] {image_id} ({variant}) " + " | ".join(
                f"{s}: eye={m.get('eye_source')} iris={m.get('iris_source')} "
                f"pupil={'est' if m.get('pupil_estimated') else 'fit'}"
                f"(c={m.get('pupil_contrast')},s={m.get('pupil_separation')})"
                for s, m in auto_meta["eyes"].items()))
    return build_labelme(image_id, w, h, eyes, fl, auto_meta), pts is not None


def load_manual_flags():
    p = DATA_DIR / "manual_flags.csv"
    if not p.exists():
        return {}
    with open(p, encoding="utf-8-sig") as f:
        return {r["image_id"]: {k: r.get(k, "0") in ("1", "true", "True") for k in IMAGE_FLAGS}
                for r in csv.DictReader(f)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--overwrite", action="store_true", help="reviewed=false 인 JSON 재생성")
    ap.add_argument("--only", nargs="*", help="특정 image_id 만 처리")
    ap.add_argument("--no-sam", action="store_true", help="SAM 없이 GrabCut 으로 안검열 추정(저품질)")
    args = ap.parse_args()

    items = list_raw_images()
    if args.only:
        items = [it for it in items if it[1]["image_id"] in set(args.only)]
    manual = load_manual_flags()
    det = FaceDetector(MODEL_PATH)
    sam = None
    if not args.no_sam:
        if SAM_CKPT.exists():
            sam = SamSegmenter(SAM_CKPT)
            print(f"SAM 사용: {SAM_CKPT.name} ({sam.device})")
        else:
            print(f"[WARN] SAM 가중치 없음({SAM_CKPT}) → GrabCut 사용. README 의 다운로드 안내 참고")
    n_ok = n_skip = n_fail = 0
    for src, meta in items:
        iid = meta["image_id"]
        dst = IMG_DIR / f"{iid}.jpg"
        copy_image(src, dst)
        jpath = LABELME_DIR / f"{iid}.json"
        if jpath.exists():
            old = load_json(jpath)
            if not args.overwrite or old.get("flags", {}).get("reviewed"):
                n_skip += 1
                continue
        js, ok = label_image(imread(dst), det, sam, iid, manual.get(iid, {}))
        n_ok += int(ok)
        n_fail += int(not ok)
        save_json(jpath, js)
    print(f"\n완료: 라벨 생성 {n_ok}, 건너뜀 {n_skip}, 실패 {n_fail} / 총 {len(items)}")


if __name__ == "__main__":
    main()
