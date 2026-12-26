"""사시 편위 측정: 내사시 / 외사시 / 상사시 / 하사시 + 편위량(프리즘디옵터 Δ, 도°).

입력은 LabelMe JSON(라벨 원본) + 원본 사진. 라벨을 LabelMe 로 고치면 측정값도 바로 바뀐다.
부호: 수평 H  + 외편위(exo) / − 내편위(eso),   수직 V  + 우안이 위(우안 상사시 ≡ 좌안 하사시)

세 가지 관측
------------
1) R  각막 반사 패턴 정합 (Hirschberg 원리의 양안 비교) ― 해부학과 무관, 가장 정확
   이 데이터의 사진은 카메라 플래시가 아닌 창문·실내조명 아래서 찍혀 반사점이 중앙에 있지 않다.
   먼 광원의 반사 패턴은 두 눈이 정렬돼 있으면 각 홍채 중심 기준으로 같은 자리에 맺히고,
   한 눈이 θ 돌아가면 그 눈의 패턴 전체가 반대 방향으로 ≈4.8 mm·sinθ 밀린다 → 1 mm ≈ 21Δ(HR).
   두 각막의 하이라이트 지도를 홍채 반경으로 정규화해 마스크 정규화상관(NCC, FFT)으로 이동량 T(mm) 를 찾는다.
       R = −HR·T_x − h0,   V_R = −HR·T_y − v0          (h0: 카메라 주시 폭주·kappa 등 정렬 눈의 기준값)
   반사가 없거나 정합이 모호/불안정하면 쓰지 않는다 (reg_ok=0, reg_reason 에 사유).

2) 내안각 기준 홍채 위치 ― 항상 계산 가능
   홍채 중심이 내안각에서 귀쪽으로 a mm (축 = 두 내안각을 잇는 선, 척도 = 양안 평균 HVID 11.7 mm).
   외안각은 쓰지 않는다: SAM 안검열 마스크가 바깥 눈꼬리에서 속눈썹 그늘로 새어 2–7 mm 씩 흔들린다
   (ViT-H/ViT-B 재측정 비교: 외안각 포함 시 사진 24/53장이 10Δ 이상 달라짐, 내안각 기준 3/53장).
   눈별 h_s = K·(a_s − a0)  (K = 10Δ/mm: 회전중심–홍채면 ≈10 mm)
       S = h_OD + h_OS   (합: 주시 방향(version)과 무관, 사람마다 눈 사이 간격 차이(해부학)가 그대로 들어감)
       D = h_OD − h_OS   (차: 좌우 대칭 해부학은 상쇄, 대신 어느 눈이 돌아갔는지·주시 방향에 민감)
       V = K·(y_OD − y_OS)  (내안각선에 수직인 홍채 높이 차)

3) 주시안 가설 결합 (새 사람 1장 판정의 핵심)
   한 눈이 카메라를 보고 다른 눈이 d 만큼 돌아갔다면  S ≈ d,  D ≈ +d(우안 편위) / −d(좌안 편위),  R ≈ d.
   두 가설 각각 역분산 가중 추정 + 잔차 χ² → 사후확률로 편위안과 편위량, 불확실성(σ)을 낸다.
   같은 환자의 다른 사진에서 반사 정합이 성공했다면 (S − R) 중앙값을 그 환자의 해부학 편향으로 빼 준다
   (patient bias, 자기 사진 제외 leave-one-out, 경험적 베이즈 수축). 새 사람 사진 1장에는 편향 보정이 없다.

수직은 위·아래 각막윤부가 둘 다 눈꺼풀에 가려진 눈이 있으면 판정 보류.
기준값·잡음은 `--calibrate` 로 정렬 상태를 아는 사진(PDF 기록상 사위·회복 환자 + 반사 정합 성공 사진)에서 추정하며,
리포트의 '새 사람 평가'는 그 환자를 빼고 보정한 값(LOPO)으로 편향 보정 없이 판정한 결과다.

실행
    python scripts/deviation.py --calibrate     # 기준값 추정 → data/deviation_calibration.json
    python scripts/deviation.py [--overlay]     # 측정 → data/csv/deviation*.csv + PDF 정답 비교 리포트
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (CSV_DIR, DATA_DIR, HVID_MM, IMG_DIR, LABELME_DIR, SIDES, imread, imwrite,  # noqa: E402
                    list_raw_images, load_json, parse_labelme)

CAL_PATH = DATA_DIR / "deviation_calibration.json"
DEV_OVERLAY_DIR = DATA_DIR / "overlays_deviation"

DEFAULT_CAL = {
    # 물리 상수는 동아시아 소아 문헌의 중앙값 (README §13.1). 이전 값 HR 21 / K 10 과 판정은 같고 크기 오차는 작다.
    "hirschberg_pd_per_mm": 19.9,       # 반사-홍채중심 상대 변위 1mm 당 Δ: 일본 소아 19.9±1.9 (Hasebe 1998, n=131)
    "limbal_pd_per_mm": 9.3,            # 홍채 중심 이동 1mm 당 Δ = 100/(회전중심–홍채면 거리 ≈10.8mm: 회전중심 13.0–14.7mm
                                        #   (성인 13.5–15.3mm 를 소아 안축장으로 줄임) − 보이는 홍채면 깊이 3.0mm), 문헌 범위 8.4–10
    "medial_a0_mm": 9.0,                # 정렬된 눈: 홍채 중심이 내안각에서 귀쪽 a0 mm
    "medial_y0_mm": 0.0,                # 정렬된 눈: 홍채 중심이 내안각선 위 y0 mm
    "reflex_h0_pd": 7.0,                # 정렬된 눈의 반사 패턴 수평 기준값 (≈ 카메라 주시 폭주 = 동공간거리/촬영거리)
    "reflex_v0_pd": 0.0,
    "sigma_reflex_h_pd": 6.0,           # 사진 1장 측정 잡음(SD)
    "sigma_reflex_v_pd": 6.0,
    "sigma_canthal_within_h_pd": 6.0,   # S: 같은 사람 사진 간 잡음
    "sigma_canthal_within_v_pd": 6.0,
    "sigma_anat_h_pd": 12.0,            # S: 사람 간 해부학 편향 (환자 보정 없을 때 추가)
    "sigma_anat_v_pd": 6.0,
    "sigma_asym_within_h_pd": 6.0,      # D: 같은 사람 사진 간 (주시 방향 흔들림·라벨 잡음)
    "sigma_asym_anat_h_pd": 6.0,        # D: 사람 간 좌우 비대칭
    "normal_h_pd": 10.0,                # |H| 미만 → 정상범위 (사진 측정 오차 이내)
    "normal_v_pd": 10.0,
    "grade_h_pd": [10, 20, 35],         # 정상범위 / 경도 / 중등도 / 고도 경계
    "grade_v_pd": [10, 15, 25],
    "min_limbus_frac": 0.25,            # 위 또는 아래 각막윤부가 이 비율 이상 보여야 수직 판정
    "eye_prob": 0.75,                   # 편위안 판정: 가설 사후확률 이 값 이상
    "conf_sigma_pd": [7.0, 12.0],       # 수평 σ ≤7 high, ≤12 medium, 그 외 low (불일치·QC 경고 시 한 단계 낮춤)
    "iris_lr_tol": 0.12,                # 양안 홍채 반경비 |log| 허용치 (초과 시 QC 경고: 척도/분할 오류 의심)
    "min_iris_r_px": 20.0,              # 홍채 반경이 이보다 작으면 QC 경고 (1px ≈ 58.5/r Δ; 우리 촬영은 39–202px)
    "reg": {"step_mm": 0.08, "half_mm": 6.4, "tmax_mm": 3.0, "min_peak": 0.45, "min_margin": 0.12,
            "bg_mm": [1.2, 2.0], "max_unstable_mm": 0.3,
            "v_gate_pd": 28.0},                 # 반사 수직 − 기하 수직 허용폭 = 3·hypot(반사 σ 6, 기하 수직 σ ≈7)
    # 나이별 a0: 얼굴이 자라며 내안각–동공 거리가 늘어난다(HVID 는 4세 이후 일정 → mm 척도에서 a 가 커짐).
    # 절대값은 촬영·랜드마크 정의마다 달라 우리 보정값(medial_a0_mm = a0_ref_age 세의 값)을 쓰고, 나이에 따른 '변화량'만
    # 문헌 곡선에서 가져온다: Wei 2019 Aesthetic Plast Surg 43:102 (중국 소아 3–15세, 나이별 50명) (IPD−내안각간거리)/2,
    # 성인 Gao 2025 QIMS (한족 성인 남녀 평균). AAF(동아시아 얼굴, 같은 측정 경로) 2→9세 0.30mm/년 으로 독립 확인 (README §13).
    "a0_age_adjust": True,
    "a0_ref_age": 11.0,
    "a0_age_curve": [[3, 6, 9, 12, 15, 20], [9.59, 10.35, 11.53, 12.57, 13.27, 13.5]],
    # 곡선 변화량에 곱하는 비율 λ와 그 불확실성. 우리 a0 는 같은 나이 Wei 값의 0.77 배(척도·정의 차이가 곱셈이면 기울기도
    # 같은 비율), 우리 보정 환자 5명의 기울기 0.22±0.12mm/년 = Wei 의 0.69 배, AAF(홍채 반경 7–8px 저해상도) 0.09–0.26
    # → λ = 0.75, 불확실성 0.35. 보정 나이에서 멀수록 S σ 에 2K·|Δa0_Wei(age)|·0.35 를 더한다 (외삽 경고).
    "a0_age_scale": 0.75,
    "a0_age_scale_sd": 0.35,
    "age_unknown_range": [3, 15],       # 나이를 모를 때: 이 범위에 고르게 있다고 보고 a0 는 곡선의 범위 평균, S σ 는 그 SD 만큼 키운다
    # 사람 간 S 편향 σ 의 문헌 사전분포 (척도 역카이제곱, 켤레 갱신). S = K·(a_OD + a_OS − 2a0) 이고 a_OD + a_OS =
    # IPD − 내안각간거리 → Wei 2019 같은 나이 안 (IPD−내안각간거리) SD 1.8–2.3mm → 2.0mm, Δ 로는 K × 2.0.
    # 자유도 ν0 는 4 로 낮게(다른 촬영·측정이라 데이터보다 크게 믿지 않음).
    "prior_sigma_anat_h_mm": 2.0,
    "prior_sigma_anat_h_nu": 4,
    "calibrated_from": None,
}

TYPE_KO = {"eso": "내사시", "exo": "외사시", "hyper": "상사시", "hypo": "하사시"}
GRADE_KO = ["정상범위", "경도", "중등도", "고도"]
EYE_KO = {"OD": "우안", "OS": "좌안", "OU": "양안", "": ""}


def load_cal() -> dict:
    cal = json.loads(json.dumps(DEFAULT_CAL))
    if CAL_PATH.exists():
        with open(CAL_PATH, encoding="utf-8") as f:
            user = json.load(f)
        if "medial_a0_mm" not in user:          # 이전 형식(외안각 포함 중점 기준) → 기본값 사용, --calibrate 필요
            print("[WARN] 보정 파일이 이전 형식입니다. `python scripts/deviation.py --calibrate` 를 실행하세요.")
            return cal
        reg = {**cal["reg"], **user.get("reg", {})}
        if "a0_age_adjust" not in user:         # 나이 보정 이전에 만든 보정 파일: a0 가 나이 무관 값 → 보정 끄고 사용
            user["a0_age_adjust"] = False
        cal.update(user)
        cal["reg"] = reg
    return cal


def pd_to_deg(v):
    return float(np.degrees(np.arctan(v / 100.0))) if v is not None and np.isfinite(v) else None


def _r(v, k=1):
    return None if v is None or not np.isfinite(v) else round(float(v), k)


def _nn(v):
    """NaN/None → None, 그 외 float."""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) else f


def _a0_curve_delta(age, cal) -> float:
    """문헌 곡선에서 나이 age 와 기준 나이의 a0 차 (mm, λ 곱하기 전). 나이 모름·보정 끔 → 0. 곡선 밖은 끝값."""
    age = _nn(age)
    if not cal.get("a0_age_adjust") or age is None:
        return 0.0
    ages, vals = cal.get("a0_age_curve", DEFAULT_CAL["a0_age_curve"])
    return float(np.interp(age, ages, vals) - np.interp(cal.get("a0_ref_age", 11.0), ages, vals))


def sigma_age_unknown_pd(cal) -> float:
    """나이를 모를 때 S 에 더할 σ (Δ) = 2K × λ × (age_unknown_range 에 고르게 분포한 나이의 문헌 곡선 SD)."""
    if not cal.get("a0_age_adjust"):
        return 0.0
    lo, hi = cal.get("age_unknown_range", [3, 15])
    ages, vals = cal.get("a0_age_curve", DEFAULT_CAL["a0_age_curve"])
    g = np.interp(np.linspace(lo, hi, 121), ages, vals)
    return float(2 * cal["limbal_pd_per_mm"] * cal.get("a0_age_scale", 1.0) * g.std())


def _a0_unknown_delta(cal) -> float:
    """나이를 모를 때: age_unknown_range 에 고르게 분포한 나이의 문헌 곡선 평균 − 기준 나이 값 (mm, λ 곱하기 전).
    sigma_age_unknown_pd 가 이 평균 둘레의 SD 이므로, 점추정도 같은 평균을 써야 σ 와 맞는다
    (기준 나이 11세 값을 쓰면 3–15세 아이에게 평균 −0.56mm → S 가 내사시 쪽으로 약 10Δ 치우친다)."""
    lo, hi = cal.get("age_unknown_range", [3, 15])
    ages, vals = cal.get("a0_age_curve", DEFAULT_CAL["a0_age_curve"])
    g = np.interp(np.linspace(lo, hi, 121), ages, vals)
    return float(g.mean() - np.interp(cal.get("a0_ref_age", 11.0), ages, vals))


def a0_age_offset_mm(age, cal) -> float:
    """나이 age 의 a0 − 기준 나이(a0_ref_age)의 a0 (mm, 한 눈) = λ × 문헌 곡선 차. 나이 모름 → 범위 평균 기준."""
    lam = cal.get("a0_age_scale", 1.0)
    if cal.get("a0_age_adjust") and _nn(age) is None:
        return lam * _a0_unknown_delta(cal)
    return lam * _a0_curve_delta(age, cal)


def _a0_offsets(df, cal) -> pd.Series:
    ages = df["age"] if "age" in df.columns else pd.Series(np.nan, index=df.index)
    return pd.Series([a0_age_offset_mm(a, cal) for a in ages], index=df.index, dtype=float)


# ============================================================ 기하
def _canthi(e, side):
    med, lat = e["medial_canthus"], e["lateral_canthus"]
    if med is None or lat is None:           # 라벨에 없으면 안검열 다각형의 좌우 끝점
        p = e["eye"]
        left, right = p[np.argmin(p[:, 0])], p[np.argmax(p[:, 0])]
        m2, l2 = (right, left) if side == "OD" else (left, right)
        med = m2 if med is None else med
        lat = l2 if lat is None else lat
    return np.asarray(med, float), np.asarray(lat, float)


def face_frame(eyes) -> np.ndarray:
    """얼굴 좌표계 R (2x2). R[0] = x축(OD 내안각 → OS 내안각, 영상 오른쪽), R[1] = y축(아래)."""
    med = [_canthi(eyes[s], s)[0] for s in SIDES]
    ex = med[1] - med[0]
    ex = ex / max(1e-9, np.linalg.norm(ex))
    return np.stack([ex, np.array([-ex[1], ex[0]])])


def binocular_scale(eyes) -> float:
    """양안 공통 척도 px/mm (두 홍채 지름 평균 / HVID). 눈별 척도를 쓰면 반경 오차가 그대로 편위로 들어간다."""
    return float(np.mean([2 * eyes[s]["iris"][1] / HVID_MM for s in SIDES]))


def eye_geometry(e, side, R, ppm):
    """홍채 중심의 내안각 기준 위치: a = 귀쪽 mm, y = 위쪽 mm (얼굴 좌표, 양안 공통 척도)."""
    (c, _) = e["iris"]
    med, _ = _canthi(e, side)
    d = R @ (np.asarray(c, float) - med) / ppm
    ts = -1.0 if side == "OD" else 1.0       # 귀쪽 방향: OD = 영상 왼쪽(−x), OS = 영상 오른쪽(+x)
    return dict(a_temporal_mm=float(d[0] * ts), y_up_mm=float(-d[1]), px_per_mm=float(ppm), med=med, ts=ts)


def limbus_visibility(e, R):
    """홍채 원의 위(55–125°)/아래(235–305°) 호 중 안검열 안에 보이는 비율. 수직 중심 결정 가능 여부."""
    (c, r) = e["iris"]
    poly = np.asarray(e["eye"], np.float32).reshape(-1, 1, 2)
    up = -R[1]

    def frac(a0, a1):
        th = np.radians(np.linspace(a0, a1, 29))
        pts = np.asarray(c) + r * (np.cos(th)[:, None] * R[0] + np.sin(th)[:, None] * up)
        return float(np.mean([cv2.pointPolygonTest(poly, (float(x), float(y)), True) >= 1.0 for x, y in pts]))
    return frac(55, 125), frac(235, 305)


# ============================================================ 반사 패턴 정합
def _sample_cornea(gray, e, R, cfg, bg_mm):
    step, half = cfg["step_mm"], cfg["half_mm"]
    g = np.arange(-half, half + 1e-9, step)
    U, V = np.meshgrid(g, g)
    (c, r) = e["iris"]
    ppm = 2 * r / HVID_MM
    pts = np.asarray(c)[None, None, :] + ppm * (U[..., None] * R[0] + V[..., None] * R[1])
    mx, my = pts[..., 0].astype(np.float32), pts[..., 1].astype(np.float32)
    val = cv2.remap(gray, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    em = np.zeros(gray.shape[:2], np.uint8)
    cv2.fillPoly(em, [np.round(e["eye"]).astype(np.int32)], 1)
    em = cv2.erode(em, np.ones((3, 3), np.uint8))
    inside = cv2.remap(em, mx, my, cv2.INTER_NEAREST) > 0
    valid = inside & (np.hypot(U, V) * ppm <= 0.9 * r)     # 각막윤부 경계 제외 (정합이 0 으로 끌려가는 것 방지)
    v = val.copy()
    v[~valid] = np.median(val[valid]) if valid.any() else 0
    k = 2 * int(round(bg_mm / step)) + 1                   # bg_mm 보다 작은 밝은 구조 = 반사
    bg = cv2.medianBlur(np.clip(v, 0, 255).astype(np.uint8), k).astype(np.float32)
    s = np.clip(v - bg, 0, None)
    s[~valid] = 0
    return s, valid


def _xcorr(f, g, K, N):
    """Σ_p f(p)·g(p+k), k ∈ [−K, K]² (영 채움 FFT, N ≥ n+K 이면 순환 겹침 없음)."""
    from scipy import fft
    c = fft.irfft2(np.conj(fft.rfft2(f, s=(N, N))) * fft.rfft2(g, s=(N, N)), s=(N, N))
    idx = np.r_[N - K:N, 0:K + 1]
    return c[np.ix_(idx, idx)]


def _ncc_map(s1, m1, s2, m2, K, min_overlap=0.35):
    """마스크 정규화상관 C[ky+K, kx+K] (OD 패턴 p ↔ OS 패턴 p+k, 겹치는 유효 영역에서만).

    FFT 로 겹침 화소 수·합·제곱합·곱합을 한 번에 구한다 (Padfield 2012). 아래 _ncc_map_direct 와 같은 값, 약 50배 빠름.
    """
    from scipy import fft
    n = s1.shape[0]
    N = fft.next_fast_len(n + K + 1)
    a, b = np.where(m1, s1, 0.0).astype(np.float64), np.where(m2, s2, 0.0).astype(np.float64)
    fm1, fm2 = m1.astype(np.float64), m2.astype(np.float64)
    cnt = np.rint(_xcorr(fm1, fm2, K, N))
    sa, sb = _xcorr(a, fm2, K, N), _xcorr(fm1, b, K, N)
    saa, sbb = _xcorr(a * a, fm2, K, N), _xcorr(fm1, b * b, K, N)
    sab = _xcorr(a, b, K, N)
    with np.errstate(invalid="ignore", divide="ignore"):
        num = sab - sa * sb / cnt
        den = (saa - sa * sa / cnt) * (sbb - sb * sb / cnt)
        C = num / np.sqrt(den)
    need = min_overlap * min(m1.sum(), m2.sum())
    C[(cnt < need) | ~(den > 1e-9)] = np.nan
    return C.astype(np.float32)


def _ncc_map_direct(s1, m1, s2, m2, K, min_overlap=0.35):
    """검증용 직접 계산 (느림)."""
    n = s1.shape[0]
    C = np.full((2 * K + 1, 2 * K + 1), np.nan, np.float32)
    need = min_overlap * min(m1.sum(), m2.sum())
    for iy, ky in enumerate(range(-K, K + 1)):
        y0, y1 = max(0, -ky), min(n, n - ky)
        for ix, kx in enumerate(range(-K, K + 1)):
            x0, x1 = max(0, -kx), min(n, n - kx)
            m = m1[y0:y1, x0:x1] & m2[y0 + ky:y1 + ky, x0 + kx:x1 + kx]
            if m.sum() < need:
                continue
            a = s1[y0:y1, x0:x1][m]
            b = s2[y0 + ky:y1 + ky, x0 + kx:x1 + kx][m]
            a = a - a.mean()
            b = b - b.mean()
            d = math.sqrt(float((a * a).sum() * (b * b).sum()))
            if d > 0:
                C[iy, ix] = float((a * b).sum()) / d
    return C


def _subpix(C, iy, ix):
    def off(a, b, c):
        den = a - 2 * b + c
        return 0.0 if not np.isfinite(den) or abs(den) < 1e-9 else float(np.clip(0.5 * (a - c) / den, -0.5, 0.5))
    dy = off(C[iy - 1, ix], C[iy, ix], C[iy + 1, ix]) if 0 < iy < C.shape[0] - 1 else 0.0
    dx = off(C[iy, ix - 1], C[iy, ix], C[iy, ix + 1]) if 0 < ix < C.shape[1] - 1 else 0.0
    return dy, dx


def _candidates(C, step, K, sep_mm=0.6):
    """NCC 지도의 국소 최대(서로 sep_mm 이상 떨어진 봉우리) → [(tx, ty, ncc, 경계 여부)] 높은 순.

    탐색창 가장자리(1칸 이내) 봉우리는 '창 밖으로 이어지는 비탈'이라 실제 봉우리가 아니다 → edge=True.
    """
    from scipy.ndimage import maximum_filter
    Cf = np.where(np.isfinite(C), C, -1.0)
    w = 2 * int(round(sep_mm / step)) + 1
    iy, ix = np.nonzero((Cf == maximum_filter(Cf, size=w, mode="constant", cval=-1.0)) & (Cf > 0))
    out = []
    for i in np.argsort(-Cf[iy, ix]):
        y, x = int(iy[i]), int(ix[i])
        dy, dx = _subpix(C, y, x)
        edge = min(y, x) <= 1 or max(y, x) >= 2 * K - 1
        out.append(((x - K + dx) * step, (y - K + dy) * step, float(Cf[y, x]), edge))
    return out


def reflex_registration(img, eyes, R, cal, v_geo_pd=None) -> dict:
    """OS 반사 패턴이 OD 대비 얼마나 밀려 있는지 T (mm, 얼굴 좌표). 신뢰할 수 없으면 reg_ok=0.

    후보 선택(데이터 학습 없이 원리로만):
      1) 배경 척도 두 가지의 NCC 지도를 평균한 지도에서 봉우리 후보를 찾는다.
      2) 탐색창 경계 봉우리는 후보에서 뺀다(가짜 봉우리 ― 1등이든 경쟁자든).
      3) 수직 성분이 기하 수직값 V(두 각막윤부가 보일 때)와 v_gate_pd 넘게 어긋나는 후보는 뺀다.
         수평 기하값은 쓰지 않는다 → 수평 R 은 기하(S, D)와 독립인 관측으로 남는다.
      4) 남은 1등 후보가 상관 ≥ min_peak, 2등과 차이 ≥ min_margin, 척도마다 같은 자리(max_unstable_mm 안)에
         봉우리가 있어야 채택.
    """
    cfg = cal["reg"]
    gray = img.max(axis=2) if img.ndim == 3 else img          # HSV 의 V
    step = cfg["step_mm"]
    K = int(round(cfg["tmax_mm"] / step))
    maps = []
    for bg in cfg["bg_mm"]:
        s1, m1 = _sample_cornea(gray, eyes["OD"], R, cfg, bg)
        s2, m2 = _sample_cornea(gray, eyes["OS"], R, cfg, bg)
        if min(m1.sum(), m2.sum()) < 50:
            return dict(reg_ok=0, reg_reason="각막 노출 부족")
        maps.append(_ncc_map(s1, m1, s2, m2, K))
    C = np.mean(np.stack(maps), axis=0)                        # 한 척도라도 NaN 이면 NaN (보수적)
    if np.all(np.isnan(C)):
        return dict(reg_ok=0, reg_reason="겹침 부족")
    HR, v0, gate = cal["hirschberg_pd_per_mm"], cal["reflex_v0_pd"], cfg.get("v_gate_pd")
    cands, n_edge, n_vbad = [], 0, 0
    for tx, ty, c, edge in _candidates(C, step, K):
        if edge:
            n_edge += 1
            continue
        if gate is not None and v_geo_pd is not None and abs(-HR * ty - v0 - v_geo_pd) > gate:
            n_vbad += 1
            continue
        cands.append((tx, ty, c))
    if not cands:
        return dict(reg_ok=0, reg_reason="탐색 경계" if n_edge else "후보 없음", reg_n_edge=n_edge, reg_n_vbad=n_vbad)
    tx, ty, peak = cands[0]
    margin = peak - (cands[1][2] if len(cands) > 1 else 0.0)
    unstable = 0.0
    for Ci in maps:                                            # 척도별 지도에서 같은 자리에 봉우리가 있는가
        near = [math.hypot(x - tx, y - ty) for x, y, _, e in _candidates(Ci, step, K) if not e]
        unstable = max(unstable, min(near) if near else float("inf"))
    out = dict(reg_tx_mm=round(tx, 3), reg_ty_mm=round(ty, 3), reg_peak=round(peak, 3), reg_margin=round(margin, 3),
               reg_unstable_mm=round(min(unstable, 99.0), 3), reg_n_edge=n_edge, reg_n_vbad=n_vbad)
    why = []
    if peak < cfg["min_peak"]:
        why.append("상관 낮음")
    if margin < cfg["min_margin"]:
        why.append("정합 모호")
    if unstable > cfg["max_unstable_mm"]:
        why.append("정합 불안정")
    out.update(reg_ok=int(not why), reg_reason=";".join(why))
    return out


# ============================================================ 측정 (1단계: 보정값과 무관한 원시 측정)
def raw_measure(js: dict, img: np.ndarray | None, cal: dict) -> dict:
    p = parse_labelme(js)
    E = p["eyes"]
    miss = [s for s in SIDES if E[s]["eye"] is None or E[s]["iris"] is None]
    if miss:
        return dict(dev_ok=0, dev_reason="라벨 없음: " + ",".join(miss))
    R = face_frame(E)
    ppm = binocular_scale(E)
    ratio = E["OD"]["iris"][1] / E["OS"]["iris"][1]
    out = dict(dev_ok=1, dev_reason="", face_roll_deg=_r(np.degrees(np.arctan2(R[0][1], R[0][0]))),
               px_per_mm=round(ppm, 3), iris_r_ratio=round(float(ratio), 3))
    warn = []
    if abs(math.log(ratio)) > cal["iris_lr_tol"]:
        warn.append("홍채 크기 좌우 불일치")
    r_px = ppm * HVID_MM / 2
    if r_px < cal.get("min_iris_r_px", 0):
        warn.append(f"저해상도(홍채 반경 {r_px:.0f}px)")
    for s in SIDES:
        g = eye_geometry(E[s], s, R, ppm)
        top, bot = limbus_visibility(E[s], R)
        out.update({f"{s}_iris_a_temporal_mm": round(g["a_temporal_mm"], 3), f"{s}_iris_y_up_mm": round(g["y_up_mm"], 3),
                    f"{s}_limbus_top_vis": round(top, 2), f"{s}_limbus_bottom_vis": round(bot, 2),
                    f"{s}_v_constrained": int(max(top, bot) >= cal["min_limbus_frac"])})
        poly = np.asarray(E[s]["eye"], np.float32).reshape(-1, 1, 2)
        if cv2.pointPolygonTest(poly, tuple(float(v) for v in E[s]["iris"][0]), False) < 0:
            warn.append(f"{s} 홍채 중심이 안검열 밖")
    out["qc_warn"] = ";".join(warn)
    fl = js.get("flags", {})
    if img is None:
        out.update(reg_ok=0, reg_reason="영상 없음")
    elif r_px < cal.get("min_iris_r_px", 0):    # 화소 1개가 0.3mm 를 넘으면 0.08mm 간격 반사 정합은 의미 없음
        out.update(reg_ok=0, reg_reason="저해상도")
    else:
        v_ok = all(out[f"{s}_v_constrained"] for s in SIDES)
        v_geo = cal["limbal_pd_per_mm"] * (out["OD_iris_y_up_mm"] - out["OS_iris_y_up_mm"]) if v_ok else None
        out.update(reflex_registration(img, E, R, cal, v_geo))
        if fl.get("glasses") or fl.get("trial_frame"):    # 렌즈 표면 반사는 눈과 같이 움직이지 않음
            out.update(reg_ok=0, reg_reason=";".join(filter(None, [out.get("reg_reason"), "안경/시험테 반사"])))
    return out


# ============================================================ 판정 (2단계: 보정값·환자 편향 적용)
def _fuse(items):
    """[(값, σ), ...] 중 값이 있는 것만 역분산 가중 평균."""
    items = [(v, s) for v, s in items if v is not None]
    w = [1 / s ** 2 for _, s in items]
    return sum(v * wi for (v, _), wi in zip(items, w)) / sum(w), 1 / math.sqrt(sum(w))


def binocular_estimate(obs):
    """주시안 가설 결합.

    obs: [(값, σ, flip)] ― flip=True 인 관측(D)은 '좌안이 돌아갔다' 가설에서 부호가 바뀐다.
    반환: (H, σ_H, P(우안 편위), 최소 χ², 가설별 {eye: (추정, χ²)})
    """
    w = [1 / s ** 2 for _, s, _ in obs]
    sd = 1 / math.sqrt(sum(w))
    hyp = {}
    for eye, sg in (("OD", 1.0), ("OS", -1.0)):
        y = [v * (sg if flip else 1.0) for v, _, flip in obs]
        d = sum(wi * yi for wi, yi in zip(w, y)) / sum(w)
        hyp[eye] = (d, sum(wi * (yi - d) ** 2 for wi, yi in zip(w, y)))
    qmin = min(q for _, q in hyp.values())
    lk = {e: math.exp(-(q - qmin) / 2) for e, (_, q) in hyp.items()}
    p_od = lk["OD"] / (lk["OD"] + lk["OS"])
    H = p_od * hyp["OD"][0] + (1 - p_od) * hyp["OS"][0]
    var = sd ** 2 + p_od * (hyp["OD"][0] - H) ** 2 + (1 - p_od) * (hyp["OS"][0] - H) ** 2
    return H, math.sqrt(var), p_od, qmin, hyp


_D_GRID = np.arange(-120.0, 120.01, 0.5)


def strab_posterior(obs, cal):
    """P(|d| ≥ 정상범위 경계 | 관측): 사전 = π0·N(0, s0²)(정렬) + (1−π0)·N(0, τ²)(사시), 편위안 OD/OS 각 1/2.

    혼합 평균 |H| 로 판정하면, 두 가설이 모두 '큰 편위'라고 하는데 부호가 엇갈릴 때(S≈0, D 큼) 평균이 0 으로 줄어
    사시를 놓친다. 사후확률은 두 가설의 질량을 따로 더하므로 이 경우를 놓치지 않는다.
    반환: (P_strab, 가장 큰 질량의 편위안, {eye: 그 눈 가설의 |d|≥경계 질량})
    """
    thr = cal["normal_h_pd"]
    pi0, s0, tau = cal.get("prior_normal", 0.5), cal.get("prior_normal_sd_pd", 2.0), cal.get("prior_strab_sd_pd", 30.0)
    G = _D_GRID
    prior = pi0 * np.exp(-0.5 * (G / s0) ** 2) / s0 + (1 - pi0) * np.exp(-0.5 * (G / tau) ** 2) / tau
    lls = {}
    for eye, sg in (("OD", 1.0), ("OS", -1.0)):
        ll = np.zeros_like(G)
        for v, s, flip in obs:
            ll -= 0.5 * ((v - (sg if flip else 1.0) * G) / s) ** 2
        lls[eye] = ll
    m = max(ll.max() for ll in lls.values())
    post = {e: 0.5 * prior * np.exp(ll - m) for e, ll in lls.items()}
    Z = sum(p.sum() for p in post.values())
    big = np.abs(G) >= thr
    mass = {e: float(p[big].sum() / Z) for e, p in post.items()}
    mean = float(sum((p * G).sum() for p in post.values()) / Z)
    return sum(mass.values()), max(mass, key=mass.get), mass, mean


def _chi2_sf(q, dof):
    from scipy.stats import chi2
    return float(chi2.sf(q, dof))


def _grade(v, edges):
    return int(sum(abs(v) >= e for e in edges))


def finalize(raw: dict, cal: dict, bias: dict | None = None) -> dict:
    """bias = {'h': Δ, 'h_sigma': σ, 'v': Δ, 'v_sigma': σ} : 같은 환자 다른 사진에서 구한 (기하값 − 반사값)."""
    o = dict(raw)
    if not raw.get("dev_ok"):
        o["dev_summary_ko"] = "측정 불가: " + raw.get("dev_reason", "")
        return o
    bias = bias or {}
    K, HR = cal["limbal_pd_per_mm"], cal["hirschberg_pd_per_mm"]
    a0, y0 = cal["medial_a0_mm"] + a0_age_offset_mm(raw.get("age"), cal), cal["medial_y0_mm"]
    age_unknown = bool(cal.get("a0_age_adjust")) and _nn(raw.get("age")) is None
    if age_unknown:
        s_anat_h = math.hypot(cal["sigma_anat_h_pd"], sigma_age_unknown_pd(cal))
    else:                                   # 보정 나이에서 멀수록(외삽) 나이 곡선 기울기 불확실성만큼 σ 확대
        s_anat_h = math.hypot(cal["sigma_anat_h_pd"], 2 * K * abs(_a0_curve_delta(raw.get("age"), cal))
                              * cal.get("a0_age_scale_sd", 0.0))
    o["a0_used_mm"] = round(a0, 3)
    he = {s: K * (raw[f"{s}_iris_a_temporal_mm"] - a0) for s in SIDES}     # 눈별 수평 (+ 귀쪽 = 외편위)
    ve = {s: K * (raw[f"{s}_iris_y_up_mm"] - y0) for s in SIDES}           # 눈별 수직 (+ 위)
    S, D = he["OD"] + he["OS"], he["OD"] - he["OS"]
    v_c = ve["OD"] - ve["OS"]
    h_r = v_r = None
    if raw.get("reg_ok"):
        h_r = -HR * raw["reg_tx_mm"] - cal["reflex_h0_pd"]
        v_r = -HR * raw["reg_ty_mm"] - cal["reflex_v0_pd"]
    v_ok = bool(raw["OD_v_constrained"] and raw["OS_v_constrained"])

    # ---- 수평: S(환자 편향 보정 있으면 빼고, 없으면 사람 간 편향을 잡음에 포함) + D + R
    sw_h, sw_v = cal["sigma_canthal_within_h_pd"], cal["sigma_canthal_within_v_pd"]
    sr_h, sr_v = cal["sigma_reflex_h_pd"], cal["sigma_reflex_v_pd"]
    # D 는 두 눈이 같이 옆을 보는 움직임(시선 이동 v)에 2v 만큼 흔들린다(S·R 은 불변). v 를 성가신 변수로 보고 적분
    s_d = math.sqrt(cal["sigma_asym_within_h_pd"] ** 2 + cal["sigma_asym_anat_h_pd"] ** 2
                    + (2 * cal.get("sigma_version_pd", 0.0)) ** 2)
    bh, bv = _nn(bias.get("h")), _nn(bias.get("v"))
    if bh is not None:
        h_cc, s_ch = S - bh, math.hypot(sw_h, bias["h_sigma"])
    else:
        h_cc, s_ch = S, math.hypot(sw_h, s_anat_h)
    obs = [(h_cc, s_ch, False), (D, s_d, True)] + ([(h_r, sr_h, False)] if h_r is not None else [])
    H, sH, p_od, qmin, hyp = binocular_estimate(obs)
    p_cons = _chi2_sf(qmin, len(obs) - 1)
    # ---- 수직: 기하 + 반사 (가려진 각막윤부면 반사만 의미 없음 → 판정 보류)
    if bv is not None:
        v_cc, s_cv = v_c - bv, math.hypot(sw_v, bias["v_sigma"])
    else:
        v_cc, s_cv = v_c, math.hypot(sw_v, cal["sigma_anat_v_pd"])
    V, sV = _fuse([(v_cc, s_cv), (v_r if v_ok else None, sr_v)])
    o.update(dev_h_canthal_pd=_r(S), dev_h_canthal_corr_pd=_r(h_cc), dev_h_asym_pd=_r(D), dev_h_reflex_pd=_r(h_r),
             dev_h_bias_pd=_r(bh), dev_h_pd=_r(H), dev_h_deg=_r(pd_to_deg(H)), dev_h_sigma_pd=_r(sH),
             dev_h_p_od=_r(p_od, 3), dev_h_est_if_od=_r(hyp["OD"][0]), dev_h_est_if_os=_r(hyp["OS"][0]),
             dev_h_consistency_p=_r(p_cons, 3),
             dev_v_canthal_pd=_r(v_c), dev_v_canthal_corr_pd=_r(v_cc), dev_v_reflex_pd=_r(v_r),
             dev_v_bias_pd=_r(bv), dev_v_pd=_r(V), dev_v_deg=_r(pd_to_deg(V)), dev_v_sigma_pd=_r(sV))
    # 눈별: 정상 위치 대비 (+ 외편위 / 위쪽). 환자 편향은 양안에 반씩 나눠 뺀다
    for s in SIDES:
        o[f"{s}_dev_h_pd"] = _r(he[s] - (bh or 0) / 2)
        o[f"{s}_dev_v_pd"] = _r(ve[s] + (0 if bv is None else (-bv / 2 if s == "OD" else bv / 2)))

    # ---- 신뢰도
    t_hi, t_med = cal["conf_sigma_pd"]
    lvl = 2 if sH <= t_hi else 1 if sH <= t_med else 0
    inconsistent = p_cons < 0.01
    if inconsistent:
        lvl -= 1
    if raw.get("qc_warn"):
        lvl -= 1
    o["dev_h_methods_agree"] = None if h_r is None else int(not inconsistent)
    o["dev_h_conf"] = ["low", "medium", "high"][max(0, lvl)]
    if not v_ok:
        o["dev_v_conf"] = "none"
    elif v_r is not None:
        agree = abs(v_cc - v_r) <= 2 * math.hypot(s_cv, sr_v)
        o["dev_v_methods_agree"] = int(agree)
        o["dev_v_conf"] = "medium" if agree and not raw.get("qc_warn") else "low"
    else:
        o["dev_v_conf"] = "medium" if bv is not None and not raw.get("qc_warn") else "low"

    # ---- 수평 판정 + 편위안
    #   mixture: 두 가설 혼합 평균 |H| ≥ 경계 (이전 방식)
    #   bayes  : P(|d| ≥ 경계 | 관측) ≥ strab_p_cut. 사시면 질량이 가장 큰 편위안 가설의 추정값, 정상이면 사후평균을 보고
    p_strab, eye_star, mass, post_mean = strab_posterior(obs, cal)
    o["dev_h_p_strab"] = _r(p_strab, 3)
    if cal.get("h_decision", "mixture") == "bayes":
        if p_strab < cal.get("strab_p_cut", 0.5):
            h_type, h_eye, H = "ortho", "", post_mean
        else:
            H = hyp[eye_star][0]
            h_type = "exo" if H > 0 else "eso"
            h_eye = eye_star if mass[eye_star] / max(p_strab, 1e-12) >= cal["eye_prob"] else ""
            o["dev_h_p_od"] = _r(mass["OD"] / max(p_strab, 1e-12), 3)     # 사시라는 조건에서 우안이 편위안일 확률
        o.update(dev_h_pd=_r(H), dev_h_deg=_r(pd_to_deg(H)))
    elif abs(H) < cal["normal_h_pd"]:
        h_type, h_eye = "ortho", ""
    else:
        h_type = "exo" if H > 0 else "eso"
        h_eye = "OD" if p_od >= cal["eye_prob"] else "OS" if p_od <= 1 - cal["eye_prob"] else ""
    # ---- 수직 판정 (V>0: 우안이 위). 정상 위치에서 더 벗어난 눈을 편위안으로 본다
    if not v_ok:
        v_type, v_eye = "undetermined", ""
    elif abs(V) < cal["normal_v_pd"]:
        v_type, v_eye = "ortho", ""
    else:
        dv = {s: abs(o[f"{s}_dev_v_pd"]) for s in SIDES}
        if V > 0:
            v_type, v_eye = ("hyper", "OD") if dv["OD"] >= dv["OS"] else ("hypo", "OS")
        else:
            v_type, v_eye = ("hyper", "OS") if dv["OS"] >= dv["OD"] else ("hypo", "OD")
    o.update(dev_h_type=h_type, dev_h_eye=h_eye, dev_h_grade=_grade(H, cal["grade_h_pd"]),
             dev_v_type=v_type, dev_v_eye=v_eye, dev_v_grade=_grade(V, cal["grade_v_pd"]),
             dev_v_rel=("R_hyper" if V > 0 else "L_hyper") if v_type in ("hyper", "hypo") else "")
    o["dev_summary_ko"] = summary_ko(o)
    return o


def measure_labelme(js: dict, img: np.ndarray | None = None, cal: dict | None = None, bias: dict | None = None,
                    age: float | None = None):
    """LabelMe JSON 1개 → 측정·판정 dict. (새 사진 1장 판정용: 환자 편향 보정 없음)
    age(세): 나이별 a0 를 쓴다. 모르면 age_unknown_range 평균 나이의 a0 + 사람 간 σ 확대(sigma_age_unknown_pd)."""
    cal = cal or load_cal()
    return finalize({**raw_measure(js, img, cal), "age": age}, cal, bias)


def summary_ko(o: dict) -> str:
    if not o.get("dev_ok"):
        return "측정 불가: " + o.get("dev_reason", "")
    H, V = o["dev_h_pd"], o["dev_v_pd"]
    if o["dev_h_type"] == "ortho":
        h = f"수평 정상범위({H:+.0f}Δ)"
    else:
        p = o["dev_h_p_od"] if o["dev_h_eye"] == "OD" else 1 - o["dev_h_p_od"]
        eye = f"{EYE_KO[o['dev_h_eye']]} " if o["dev_h_eye"] else ""
        h = (f"{eye}{TYPE_KO[o['dev_h_type']]} {abs(H):.0f}Δ±{o['dev_h_sigma_pd']:.0f}"
             f"({abs(o['dev_h_deg']):.1f}°, {GRADE_KO[o['dev_h_grade']]})"
             + (f" [편위안 확률 {100 * p:.0f}%]" if o["dev_h_eye"] else " [편위안 불명]"))
    if o["dev_v_type"] == "undetermined":
        v = "수직 판정 보류(각막윤부 위·아래가 가려짐)"
    elif o["dev_v_type"] == "ortho":
        v = f"수직 정상범위({V:+.0f}Δ)"
    else:
        other = {"OD": "좌안", "OS": "우안"}[o["dev_v_eye"]]
        rel = "하사시" if o["dev_v_type"] == "hyper" else "상사시"
        v = (f"{EYE_KO[o['dev_v_eye']]} {TYPE_KO[o['dev_v_type']]} {abs(V):.0f}Δ({abs(o['dev_v_deg']):.1f}°, "
             f"{GRADE_KO[o['dev_v_grade']]}) (= {other} 상대 {rel})")
    tail = f" ※{o['qc_warn']}" if o.get("qc_warn") else ""
    return f"{h} / {v} [신뢰도 수평 {o['dev_h_conf']}, 수직 {o['dev_v_conf']}]{tail}"


# ============================================================ 시각화
def draw_deviation(img, js, o, cal=None):
    cal = cal or load_cal()
    E = parse_labelme(js)["eyes"]
    vis = img.copy()
    if not o.get("dev_ok"):
        return vis
    R = face_frame(E)
    ppm = binocular_scale(E)
    a0 = _nn(o.get("a0_used_mm"))           # finalize 가 쓴 나이별 a0 (없으면 보정값)
    a0, y0 = (cal["medial_a0_mm"] if a0 is None else a0), cal["medial_y0_mm"]
    for s in SIDES:
        e = E[s]
        g = eye_geometry(e, s, R, ppm)
        med = g["med"]
        normal = med + ppm * (R[0] * (g["ts"] * a0) - R[1] * y0)     # 정상 눈이면 홍채 중심이 있을 자리(인구 평균)
        (c, r) = e["iris"]
        t = max(1, int(round(r / 25)))
        P = lambda q: tuple(int(v) for v in np.round(q))  # noqa: E731
        cv2.polylines(vis, [np.round(e["eye"]).astype(np.int32)], True, (255, 255, 255), t, cv2.LINE_AA)
        cv2.circle(vis, P(c), int(round(r)), (0, 220, 0), t, cv2.LINE_AA)
        cv2.circle(vis, P(med), 2 * t + 1, (255, 0, 0), -1, cv2.LINE_AA)
        cv2.drawMarker(vis, P(normal), (0, 255, 255), cv2.MARKER_CROSS, int(r * 0.5), t)
        cv2.drawMarker(vis, P(c), (0, 220, 0), cv2.MARKER_TILTED_CROSS, int(r * 0.35), t)
        cv2.arrowedLine(vis, P(normal), P(c), (0, 0, 255), t + 1, cv2.LINE_AA, tipLength=0.25)
        for kind, col in (("reflex", (0, 255, 255)), ("glint", (255, 0, 255))):
            for poly in e[kind]:
                cv2.polylines(vis, [np.round(poly).astype(np.int32)], True, col, 1, cv2.LINE_AA)
    m0, m1 = (_canthi(E[s], s)[0] for s in SIDES)
    cv2.line(vis, tuple(int(v) for v in m0), tuple(int(v) for v in m1), (255, 0, 0), 1, cv2.LINE_AA)
    allp = np.vstack([E[s]["eye"] for s in SIDES])
    (xa, ya), (xb, yb) = allp.min(0), allp.max(0)
    w = xb - xa
    xa, xb = int(max(0, xa - 0.15 * w)), int(min(vis.shape[1], xb + 0.15 * w))
    ya, yb = int(max(0, ya - 0.22 * w)), int(min(vis.shape[0], yb + 0.15 * w))
    crop = vis[ya:yb, xa:xb]
    k = 1400 / max(1, crop.shape[1])
    crop = cv2.resize(crop, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
    code = {"eso": "ESO", "exo": "EXO", "ortho": "ortho", "hyper": "HYPER", "hypo": "HYPO", "undetermined": "n/a"}
    f = lambda v: "n/a" if _nn(v) is None else f"{v:+.0f}"  # noqa: E731
    l1 = (f"H {o['dev_h_pd']:+.0f}+-{o['dev_h_sigma_pd']:.0f}PD ({o['dev_h_deg']:+.1f}deg) {code[o['dev_h_type']]} "
          f"{o['dev_h_eye'] or ''} P(OD)={o['dev_h_p_od']:.2f} conf={o['dev_h_conf']}   reflex {f(o.get('dev_h_reflex_pd'))}"
          f" | sum S {f(o['dev_h_canthal_pd'])} | diff D {f(o['dev_h_asym_pd'])}"
          + (f" (bias {f(o.get('dev_h_bias_pd'))})" if _nn(o.get("dev_h_bias_pd")) is not None else ""))
    l2 = (f"V {o['dev_v_pd']:+.0f}PD {code[o['dev_v_type']]} {o['dev_v_eye'] or ''} conf={o['dev_v_conf']} (+ = OD higher)"
          f"   OD h{o['OD_dev_h_pd']:+.0f} v{o['OD_dev_v_pd']:+.0f} | OS h{o['OS_dev_h_pd']:+.0f} v{o['OS_dev_v_pd']:+.0f}")
    band = np.zeros((70, crop.shape[1], 3), np.uint8)
    for i, line in enumerate((l1, l2)):
        cv2.putText(band, line, (10, 28 + 32 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    return np.vstack([band, crop])


# ============================================================ 일괄 처리
REF_STATES = ("latent", "resolved")      # PDF 기록상 사진 시점에 두 눈이 정렬돼 있었을 상태
OUT_OF_SCOPE_STATES = ("intermittent",)  # 간헐성 사시는 탐지 대상이 아님 → 보정·평가에서 제외 (측정값은 in_scope=0 으로 남김)


def in_scope(df: pd.DataFrame) -> pd.Series:
    return ~df["gt_photo_state"].isin(OUT_OF_SCOPE_STATES)


def raw_all(cal) -> pd.DataFrame:
    from clinical import ClinicalDB
    raw_meta = {m["image_id"]: m for _, m in list_raw_images()}
    db = ClinicalDB()
    rows = []
    for jp in sorted(LABELME_DIR.glob("*.json")):
        iid = jp.stem
        js = load_json(jp)
        fl = js.get("flags", {})
        if fl.get("exclude"):
            continue
        meta = raw_meta.get(iid, {})
        pid = meta.get("patient_id", iid.split("_")[0])
        row = dict(image_id=iid, patient_id=pid, age=meta.get("age"), date=meta.get("date", ""),
                   folder_dx=meta.get("diagnosis_code", ""),
                   glasses=int(fl.get("glasses", False)), trial_frame=int(fl.get("trial_frame", False)),
                   reviewed=int(fl.get("reviewed", False)))
        row.update(db.photo_reference(pid, meta.get("date", "")))
        row["in_scope"] = int(row.get("gt_photo_state") not in OUT_OF_SCOPE_STATES)
        row.update(raw_measure(js, imread(IMG_DIR / f"{iid}.jpg"), cal))
        rows.append(row)
    return pd.DataFrame(rows)


def _geom_reflex(df, cal, a0=None):
    """원시 측정 df → (S, D, V, 반사 H, 반사 V) 시리즈 (보정 전). a0 를 주면 그 값으로 S 계산."""
    K, HR = cal["limbal_pd_per_mm"], cal["hirschberg_pd_per_mm"]
    a0 = cal["medial_a0_mm"] + _a0_offsets(df, cal) if a0 is None else a0
    hod, hos = K * (df["OD_iris_a_temporal_mm"] - a0), K * (df["OS_iris_a_temporal_mm"] - a0)
    vc = K * (df["OD_iris_y_up_mm"] - df["OS_iris_y_up_mm"])
    ok = df["reg_ok"] == 1
    hr = (-HR * df["reg_tx_mm"] - cal["reflex_h0_pd"]).where(ok)
    vr = (-HR * df["reg_ty_mm"] - cal["reflex_v0_pd"]).where(ok)
    return hod + hos, hod - hos, vc, hr, vr


def _shrunk_bias(d: pd.Series, s_meas: float, s_anat: float):
    """경험적 베이즈: 사진 몇 장의 (기하−반사) 차이로 구한 편향을 인구 평균(0) 쪽으로 당긴다.

    d 의 실제 흩어짐이 이론 잡음보다 크면(서로 안 맞는 사진) 그만큼 덜 믿는다.
    반환: (보정에 쓸 편향, 그 불확실성 σ, 원래 중앙값)
    """
    n = len(d)
    spread = float(d.std(ddof=1)) if n >= 2 else 0.0
    s_b = max(s_meas, spread) / math.sqrt(n)
    w = s_anat ** 2 / (s_anat ** 2 + s_b ** 2)
    post = 1 / math.sqrt(1 / s_anat ** 2 + 1 / s_b ** 2)
    return w * float(d.median()), post, float(d.median())


def patient_bias(df, cal, exclude_id=None):
    """환자별 해부학 편향 (반사 정합 성공 사진의 기하값 − 반사값, exclude_id 사진 제외, 수축 추정)."""
    S, _, vc, hr, vr = _geom_reflex(df, cal)
    v_ok = (df["OD_v_constrained"] == 1) & (df["OS_v_constrained"] == 1)
    sm_h = math.hypot(cal["sigma_canthal_within_h_pd"], cal["sigma_reflex_h_pd"])
    sm_v = math.hypot(cal["sigma_canthal_within_v_pd"], cal["sigma_reflex_v_pd"])
    out = {}
    for pid, idx in df.groupby("patient_id").groups.items():
        out[pid] = {}
        sel = [i for i in idx if df.at[i, "image_id"] != exclude_id]
        dh = (S[sel] - hr[sel]).dropna()
        dv = (vc[sel] - vr[sel])[v_ok[sel]].dropna()
        if len(dh):
            b, s, raw = _shrunk_bias(dh, sm_h, cal["sigma_anat_h_pd"])
            out[pid].update(h=b, h_sigma=s, h_raw=raw, h_n=int(len(dh)))
        if len(dv):
            b, s, raw = _shrunk_bias(dv, sm_v, cal["sigma_anat_v_pd"])
            out[pid].update(v=b, v_sigma=s, v_raw=raw, v_n=int(len(dv)))
    return out


def _clean(d: dict) -> dict:
    return {k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in d.items()}


def finalize_all(raw_df, cal, use_bias=True) -> pd.DataFrame:
    """use_bias=False: 환자 편향 보정 없이 사진 1장씩 판정 (새 사람 조건)."""
    rows = []
    ok = raw_df[raw_df["dev_ok"] == 1]
    full = patient_bias(ok, cal) if len(ok) and use_bias else {}
    for _, r in raw_df.iterrows():
        d = _clean(r.to_dict())
        bias = full.get(r["patient_id"], {})
        if use_bias and d.get("reg_ok"):        # 자기 사진이 들어간 편향은 쓰지 않음 (leave-one-out)
            bias = patient_bias(ok[ok["patient_id"] == r["patient_id"]], cal, exclude_id=r["image_id"]).get(
                r["patient_id"], {})
        rows.append(finalize(d, cal, bias))
    return pd.DataFrame(rows)


def measure_all(cal=None, overlay=False):
    cal = cal or load_cal()
    df = finalize_all(raw_all(cal), cal)
    if overlay:
        save_overlays(df, cal)
    return df


def save_overlays(df, cal):
    for _, o in df[df["dev_ok"] == 1].iterrows():
        iid = o["image_id"]
        js = load_json(LABELME_DIR / f"{iid}.json")
        imwrite(DEV_OVERLAY_DIR / f"{iid}.jpg", draw_deviation(imread(IMG_DIR / f"{iid}.jpg"), js, o.to_dict(), cal),
                [cv2.IMWRITE_JPEG_QUALITY, 90])


# ============================================================ 보정
def _pooled_within_sd(values: pd.Series, groups: pd.Series, robust=False, min_n=2):
    res = []
    for _, v in values.groupby(groups):
        v = v.dropna()
        if len(v) >= min_n:
            res.extend((v - (v.median() if robust else v.mean())).tolist())
    if len(res) < 3:
        return None
    a = np.asarray(res)
    return float(1.4826 * np.median(np.abs(a))) if robust else float(np.sqrt(np.mean(a ** 2) * len(a) / max(1, len(a) - 1)))


def _sd_upper_factor(n: int, q: float = 0.10) -> float:
    """표본 n 개로 구한 SD 의 단측 (1−q) 신뢰상한 배수 √((n−1)/χ²_q(n−1)).  n=6 → 1.76, n=12 → 1.40, n=100 → 1.10."""
    from scipy.stats import chi2
    return float(math.sqrt((n - 1) / chi2.ppf(q, n - 1))) if n >= 2 else 2.0


def _var_postmean_factor(nu: int) -> float:
    """자유도 ν 로 추정한 분산 s² 의 사후평균 배수(무정보 사전): E[σ²] = s²·ν/(ν−2) → SD 배수 √(ν/(ν−2)).

    사람 몇 명에서 구한 '사람 간 σ' 는 한두 장에 크게 흔들린다(5명 → 90% 구간 0.65–2.4배).
    점추정을 그대로 가중치에 쓰면 운 좋게 작게 나온 σ 를 과신하므로, 그 불확실성을 기댓값으로 반영한다.
    ν=3 → 1.73, ν=4 → 1.41, ν=6 → 1.22, ν=20 → 1.05.  ν ≤ 2 는 기댓값이 없어 2.0.
    """
    return float(math.sqrt(nu / (nu - 2))) if nu > 2 else 2.0


def known_alignment_residuals(df, cal):
    """정렬 상태를 아는 사진의 기하 잔차 (PDF 편위량은 쓰지 않음).

    - 반사 정합 성공 사진: 그 순간의 실제 편위 = R  →  S − R,  D − (±R)(두 가설 중 가까운 쪽)
    - 기준 환자(사위·회복) 사진 중 반사가 없는 것: 실제 편위 = 0  →  S,  D
    S 는 a0 = 0 으로 계산한 값(SA)이라 환자별 중앙값의 평균이 2K·a0 가 된다.
    나이 보정을 켜면 나이별 a0 변화량(2K·Δa0(age))을 빼서 '기준 나이의 a0' 로 맞춘다.
    """
    SA, D, _, hr, _ = _geom_reflex(df, cal, a0=0.0)
    SA = SA - 2 * cal["limbal_pd_per_mm"] * _a0_offsets(df, cal)
    isref = df["gt_photo_state"].isin(REF_STATES)
    has_r = hr.notna()
    eS = pd.Series(np.where(has_r, SA - hr, np.where(isref, SA, np.nan)), index=df.index)
    rD = np.where(np.abs(D - hr) <= np.abs(D + hr), D - hr, D + hr)
    eD = pd.Series(np.where(has_r, rD, np.where(isref, D, np.nan)), index=df.index)
    return eS, eD


def calibrate(raw_df: pd.DataFrame, base: dict, verbose_notes=True) -> dict:
    cal = json.loads(json.dumps(base))
    df = raw_df[(raw_df["dev_ok"] == 1) & in_scope(raw_df)].copy()
    ref = df[df["gt_photo_state"].isin(REF_STATES)]
    if len(ref) < 3:
        raise SystemExit("기준(정렬) 사진이 3장 미만이라 보정 불가")
    K, HR = cal["limbal_pd_per_mm"], cal["hirschberg_pd_per_mm"]
    notes = {}
    # 반사 기준값: 기준 환자의 반사 정합 사진이 2장 이상일 때만 (아니면 기본값 = 촬영거리 ~0.8 m 의 폭주 ≈7Δ)
    rr = ref[ref["reg_ok"] == 1]
    if len(rr) >= 2:
        cal["reflex_h0_pd"] = round(float(np.median(-HR * rr["reg_tx_mm"])), 2)
    rv = rr[(rr["OD_v_constrained"] == 1) & (rr["OS_v_constrained"] == 1)]
    if len(rv) >= 2:
        cal["reflex_v0_pd"] = round(float(np.median(-HR * rv["reg_ty_mm"])), 2)
    # 반사 잡음: 반사 3장 이상 환자만 (간헐 변동 배제)
    _, _, _, hr, vr = _geom_reflex(df, cal)
    s = _pooled_within_sd(hr, df["patient_id"], robust=True, min_n=3)
    if s:
        cal["sigma_reflex_h_pd"] = round(max(4.0, s), 1)
    # ---- S: a0, 사진 간 잡음, 사람 간 편향 ― 정렬 상태를 아는 사진(기준 환자 + 반사 성공)에서
    eS, eD = known_alignment_residuals(df, cal)
    bS = eS.groupby(df["patient_id"]).median().dropna()
    if len(bS) >= 3:
        cal["medial_a0_mm"] = round(float(bS.median()) / (2 * K), 3)        # 환자별 중앙값의 중앙값 (이상치 강건)
        dev_b = bS - bS.median()
        nu = len(dev_b) - 1
        s2 = float(np.sum(dev_b ** 2) / nu)
        nu0 = cal.get("prior_sigma_anat_h_nu") or 0
        s0 = cal.get("prior_sigma_anat_h_pd") or (K * cal["prior_sigma_anat_h_mm"] if cal.get("prior_sigma_anat_h_mm") else None)
        nun, s2n = nu, s2
        if nu0 and s0:                      # 켤레 갱신: 문헌 사전 + 데이터 → 사후 (척도 역카이제곱)
            nun, s2n = nu0 + nu, (nu0 * s0 ** 2 + nu * s2) / (nu0 + nu)
            sf = _chi2_sf(nu * s2 / s0 ** 2, nu)
            notes["sigma_anat_h_prior"] = dict(prior_pd=round(s0, 1), nu0=nu0, data_pd=round(math.sqrt(s2), 1), nu=nu,
                                               conflict_p=round(2 * min(sf, 1 - sf), 3))
        f = _var_postmean_factor(nun)
        cal["sigma_anat_h_pd"] = round(float(max(5.0, math.sqrt(s2n))) * f, 1)
        notes["sigma_anat_h_factor"] = round(f, 2)
    else:
        cal["medial_a0_mm"] = round(float(np.mean(np.r_[ref["OD_iris_a_temporal_mm"], ref["OS_iris_a_temporal_mm"]])), 3)
    s = _pooled_within_sd(eS, df["patient_id"])
    if s:
        cal["sigma_canthal_within_h_pd"] = round(max(4.0, s), 1)
    notes["patient_bias_S_pd"] = {k: round(v - bS.median(), 1) for k, v in bS.items()}
    # ---- D: 좌우 비대칭(사람 간, 0 기준 RMS) + 사진 간 잡음
    bD = eD.groupby(df["patient_id"]).median().dropna()
    if len(bD) >= 3:
        f = _var_postmean_factor(len(bD))                       # 0 기준 RMS → 자유도 n
        cal["sigma_asym_anat_h_pd"] = round(float(max(3.0, np.sqrt(np.mean(bD ** 2)))) * f, 1)
        notes["sigma_asym_anat_h_factor"] = round(f, 2)
    s = _pooled_within_sd(eD, df["patient_id"])
    if s:
        cal["sigma_asym_within_h_pd"] = round(max(3.0, s), 1)
    notes["patient_asym_D_pd"] = {k: round(v, 1) for k, v in bD.items()}
    # ---- 수직: y0 와 잡음. 이 데이터의 수직 정답은 모두 ≤4Δ 라 전체 사진을 '정렬'로 보고 추정 (민감도는 검증 불가)
    ys = [ref.loc[ref[f"{s}_v_constrained"] == 1, f"{s}_iris_y_up_mm"] for s in SIDES]
    if sum(len(y) for y in ys):
        cal["medial_y0_mm"] = round(float(np.mean(np.r_[ys[0], ys[1]])), 3)
    _, _, vc, _, vr = _geom_reflex(df, cal)
    v_ok = (df["OD_v_constrained"] == 1) & (df["OS_v_constrained"] == 1)
    s = _pooled_within_sd(vc[v_ok], df.loc[v_ok, "patient_id"], robust=True)
    if s:
        cal["sigma_canthal_within_v_pd"] = round(max(4.0, s), 1)
    med = vc[v_ok].groupby(df.loc[v_ok, "patient_id"]).median()
    s_anat_v = None
    if len(med) >= 4:
        s_anat_v = float(max(3.0, 1.4826 * np.median(np.abs(med - med.median()))))
        cal["sigma_anat_v_pd"] = round(s_anat_v * _var_postmean_factor(len(med) - 1), 1)
    s = _pooled_within_sd(vr[v_ok], df.loc[v_ok, "patient_id"], robust=True)
    if s:
        cal["sigma_reflex_v_pd"] = round(max(4.0, s), 1)
    # 정상범위 경계(위양성 ≈5% 목표): 사람 간 σ 를 몇 명에서만 추정하면 작게 나오기 쉬우므로 단측 90% 신뢰상한을 쓴다
    ucb = _sd_upper_factor(len(med)) if len(med) >= 4 else 1.0
    sv = math.hypot(cal["sigma_canthal_within_v_pd"], (s_anat_v or cal["sigma_anat_v_pd"]) * ucb)
    cal["normal_v_pd"] = float(max(10.0, round(2 * sv)))
    notes["normal_v_rule"] = f"2 x hypot(사진 간 σ, 사람 간 σ x {ucb:.2f}) (사람 {len(med)}명 → SD 단측 90% 상한)"
    cal["grade_v_pd"] = [cal["normal_v_pd"], cal["normal_v_pd"] + 5, cal["normal_v_pd"] + 15]
    cal["calibrated_from"] = dict(
        rule=("정렬 상태를 아는 사진만 사용 (PDF 편위량은 쓰지 않음): 반사 정합 성공 사진(실제 편위=R) + "
              f"PDF 기록상 사진 시점 상태가 {list(REF_STATES)} 인 환자 사진(실제 편위=0). "
              f"{list(OUT_OF_SCOPE_STATES)} 환자는 대상 아님 → 제외"),
        excluded_patients=sorted(raw_df.loc[~in_scope(raw_df), "patient_id"].unique().tolist()),
        reference_patients=sorted(ref["patient_id"].unique().tolist()),
        known_alignment_patients=sorted(bS.index.tolist()),
        n_known_alignment_photos=int(eS.notna().sum()), n_reflex_ok=int(hr.notna().sum()),
        n_vertical_usable=int(v_ok.sum()), **(notes if verbose_notes else {}))
    return cal


# ============================================================ 리포트
def patient_table(df: pd.DataFrame, cal=None) -> pd.DataFrame:
    cal = cal or load_cal()
    ok = df[df["dev_ok"] == 1].copy()
    for c in ("gt_h_pd", "dev_h_pd", "dev_h_sigma_pd", "dev_h_p_od", "dev_h_reflex_pd", "dev_h_canthal_pd", "dev_h_asym_pd",
              "dev_h_bias_pd", "OD_dev_h_pd", "OS_dev_h_pd", "dev_v_pd"):
        ok[c] = pd.to_numeric(ok[c], errors="coerce")
    g = ok.groupby("patient_id")

    def frac(col, val):
        return g[col].apply(lambda s: float((s == val).mean()))
    t = pd.DataFrame(dict(
        n=g.size(), folder_dx=g["folder_dx"].first(), pdf_type=g["gt_pdf_type"].first(),
        photo_state=g["gt_photo_state"].first(), gt_h_pd=g["gt_h_pd"].median(), gt_h_eye=g["gt_h_eye"].first(),
        h_pd=g["dev_h_pd"].median(), h_pd_maxabs=g["dev_h_pd"].apply(lambda s: s.loc[s.abs().idxmax()]),
        h_sigma=g["dev_h_sigma_pd"].median(), p_od=g["dev_h_p_od"].median(),
        h_reflex=g["dev_h_reflex_pd"].median(), n_reflex=g["reg_ok"].sum(), h_sum=g["dev_h_canthal_pd"].median(),
        h_diff=g["dev_h_asym_pd"].median(), h_bias=g["dev_h_bias_pd"].median(),
        OD_h=g["OD_dev_h_pd"].median(), OS_h=g["OS_dev_h_pd"].median(),
        exo_frac=frac("dev_h_type", "exo"), eso_frac=frac("dev_h_type", "eso"),
        conf_high=frac("dev_h_conf", "high"),
        v_pd=g["dev_v_pd"].median(), n_v=g["dev_v_type"].apply(lambda s: int((s != "undetermined").sum())),
        v_flag=g["dev_v_type"].apply(lambda s: int(s.isin(["hyper", "hypo"]).sum())), gt_v=g["gt_v_dir"].first(),
    ))
    thr = cal["normal_h_pd"]
    t["h_type"] = t["h_pd"].apply(lambda v: "ortho" if abs(v) < thr else ("exo" if v > 0 else "eso"))
    t["h_deg"] = t["h_pd"].apply(pd_to_deg)
    pe = cal["eye_prob"]
    t["h_eye"] = ["" if ty == "ortho" else "OD" if p >= pe else "OS" if p <= 1 - pe else ""
                  for p, ty in zip(t["p_od"], t["h_type"])]
    t["h_abs_err"] = (t["h_pd"] - t["gt_h_pd"]).abs()
    t["in_scope"] = (~t["photo_state"].isin(OUT_OF_SCOPE_STATES)).astype(int)
    return t.reset_index()


def evaluate_new_subject(raw_df: pd.DataFrame, base: dict) -> pd.DataFrame:
    """새 사람 조건: 환자마다 그 환자를 뺀 데이터로 보정(LOPO) → 환자 편향 보정 없이 사진 1장씩 판정."""
    rows = []
    for pid in sorted(raw_df.loc[in_scope(raw_df), "patient_id"].unique()):
        cal_p = calibrate(raw_df[raw_df["patient_id"] != pid], base, verbose_notes=False)
        me = raw_df[raw_df["patient_id"] == pid]
        rows.append(finalize_all(me, cal_p, use_bias=False))
    return pd.concat(rows, ignore_index=True)


def evaluate_known_alignment(raw_df: pd.DataFrame, base: dict) -> pd.DataFrame:
    """PDF 편위량 없이 검증: 정렬 상태를 아는 사진(반사 성공 → 진값 R, 기준 환자 → 진값 0)에서
    반사를 빼고(기하만) LOPO 보정·편향 보정 없이 추정한 값의 오차. S 단독(이전 방식)과 S+D 가설 결합을 비교."""
    rows = []
    ok = raw_df[(raw_df["dev_ok"] == 1) & in_scope(raw_df)]
    for pid in sorted(ok["patient_id"].unique()):
        cal_p = calibrate(ok[ok["patient_id"] != pid], base, verbose_notes=False)
        sS = math.hypot(cal_p["sigma_canthal_within_h_pd"], cal_p["sigma_anat_h_pd"])
        for _, r in ok[ok["patient_id"] == pid].iterrows():
            d = _clean(r.to_dict())
            truth = None
            if d.get("reg_ok"):
                truth = -cal_p["hirschberg_pd_per_mm"] * d["reg_tx_mm"] - cal_p["reflex_h0_pd"]
            elif r["gt_photo_state"] in REF_STATES:
                truth = 0.0
            if truth is None:
                continue
            o = finalize({**d, "reg_ok": 0}, cal_p, None)
            rows.append(dict(image_id=r["image_id"], patient_id=pid, truth=round(truth, 1), S_only=o["dev_h_canthal_pd"],
                             model=o["dev_h_pd"], model_sigma=o["dev_h_sigma_pd"], model_conf=o["dev_h_conf"],
                             D=o["dev_h_asym_pd"], p_od=o["dev_h_p_od"], within_2sigma=int(
                                 abs(o["dev_h_pd"] - truth) <= 2 * o["dev_h_sigma_pd"])))
    return pd.DataFrame(rows)


def _known_metrics(k: pd.DataFrame) -> str:
    out = []
    for col in ("S_only", "model"):
        e = k[col] - k["truth"]
        out.append(f"{col}: RMSE {np.sqrt((e ** 2).mean()):.1f}Δ MAE {e.abs().mean():.1f}Δ |오차|<10Δ {int((e.abs() < 10).sum())}/{len(e)}")
    return (f"[정렬 상태를 아는 사진 {len(k)}장 / 환자 {k['patient_id'].nunique()}명, 기하만·LOPO·편향보정 없음] "
            + " | ".join(out) + f" | 모델 ±2σ 안 {int(k['within_2sigma'].sum())}/{len(k)}")


def _metrics(t):
    t = t[t["in_scope"] == 1]
    ev = t[~t["photo_state"].isin(REF_STATES) & t["gt_h_pd"].notna()]
    ref = t[t["photo_state"].isin(REF_STATES)]
    tail = (f" | [정렬 기준 환자 {len(ref)}명] 정상범위 판정 {int((ref['h_type'] == 'ortho').sum())}/{len(ref)}")
    if not len(ev):
        return tail.lstrip(" |")
    agree = sum(np.sign(a) == np.sign(b) for a, b in zip(ev["h_pd"], ev["gt_h_pd"]))
    each = ", ".join(f"{r.patient_id} {r.h_pd:+.0f} vs {r.gt_h_pd:+.0f}" for r in ev.itertuples())
    r = f"r={np.corrcoef(ev['h_pd'], ev['gt_h_pd'])[0, 1]:.2f}  " if len(ev) >= 3 else ""
    return (f"[PDF 정량 편위 환자 {len(ev)}명, 사진 중앙값 vs PDF] {r}MAE={ev['h_abs_err'].mean():.1f}Δ  "
            f"부호 일치 {agree}/{len(ev)} ({each})" + tail)


def report(df: pd.DataFrame, raw_df: pd.DataFrame, cal: dict, new_df: pd.DataFrame | None = None,
           known_df: pd.DataFrame | None = None):
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    cols = ["patient_id", "n", "folder_dx", "photo_state", "gt_h_pd", "gt_h_eye", "h_pd", "h_sigma", "h_type", "h_eye",
            "p_od", "h_reflex", "n_reflex", "h_sum", "h_diff", "h_bias", "conf_high", "v_pd", "n_v", "v_flag", "gt_v"]
    t = patient_table(df, cal)
    print("\n=== 환자별 (사진 중앙값, 같은 환자 반사 사진으로 편향 보정) vs PDF 기록 ===  [H: + 외편위 / − 내편위 (Δ)]")
    print(t[cols + ["in_scope"]].round(2).to_string(index=False))
    print(_metrics(t))
    print(f"  ※ 간헐성 사시(대상 아님) 환자 {sorted(t.loc[t['in_scope'] == 0, 'patient_id'].tolist())}: "
          "측정만 하고 보정·평가에서 제외")
    for _, r in t[t["gt_h_pd"].isna() & (t["in_scope"] == 1)].iterrows():
        print(f"  환자 {r.patient_id}: PDF 정량값 없음 → 측정 {r.h_pd:+.0f}Δ {r.h_type} {r.h_eye}  (PDF: {r.pdf_type})")
    if new_df is not None:
        tn = patient_table(new_df, cal)
        print("\n=== 새 사람 평가: 그 환자를 뺀 보정(LOPO) + 편향 보정 없음 (사진 1장 판정의 실제 성능) ===")
        print(tn[cols].round(2).to_string(index=False))
        print(_metrics(tn))
        ok = new_df[new_df["dev_ok"] == 1]
        print(f"  사진 {len(ok)}장 신뢰도 {ok['dev_h_conf'].value_counts().to_dict()}")
    if known_df is not None and len(known_df):
        print("\n=== PDF 없이 검증: 정렬 상태를 아는 사진에서 기하 추정 오차 (진값 = 반사 R 또는 기준 환자 0) ===")
        print(_known_metrics(known_df))
    ok = df[df["dev_ok"] == 1]
    vt = ok["dev_v_type"]
    print(f"\n사진 {len(ok)}장 | 반사 정합 성공 {int(ok['reg_ok'].sum())}장 | 수평 신뢰도 "
          f"{ok['dev_h_conf'].value_counts().to_dict()} | QC 경고 {int((ok['qc_warn'] != '').sum())}장 | 수직 판정가능 "
          f"{int((vt != 'undetermined').sum())}장 중 상/하사시 판정 {int(vt.isin(['hyper', 'hypo']).sum())}장 "
          "(이 데이터 실제 수직편위 ≤4Δ → 위양성)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--calibrate", action="store_true", help="기준값 추정 후 data/deviation_calibration.json 저장")
    ap.add_argument("--overlay", action="store_true", help="data/overlays_deviation/ 시각화 저장")
    ap.add_argument("--no-new-subject", action="store_true", help="새 사람(LOPO) 평가 생략")
    args = ap.parse_args()
    base = json.loads(json.dumps(DEFAULT_CAL))
    cal = base if args.calibrate else load_cal()
    raw = raw_all(cal)
    if args.calibrate:
        cal = calibrate(raw, base)
        with open(CAL_PATH, "w", encoding="utf-8") as f:
            json.dump(cal, f, ensure_ascii=False, indent=2)
        print(f"보정값 저장: {CAL_PATH}")
        print(json.dumps({k: v for k, v in cal.items() if k not in ("calibrated_from", "reg")}, ensure_ascii=False))
        print("환자별 S 편향:", cal["calibrated_from"].get("patient_bias_S_pd"))
        print("환자별 D 비대칭:", cal["calibrated_from"].get("patient_asym_D_pd"))
    df = finalize_all(raw, cal)
    if args.overlay:
        save_overlays(df, cal)
    CSV_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(CSV_DIR / "deviation.csv", index=False, encoding="utf-8-sig")
    patient_table(df, cal).to_csv(CSV_DIR / "deviation_patient.csv", index=False, encoding="utf-8-sig")
    new_df = known_df = None
    if not args.no_new_subject:
        new_df = evaluate_new_subject(raw, base)
        new_df.to_csv(CSV_DIR / "deviation_new_subject.csv", index=False, encoding="utf-8-sig")
        known_df = evaluate_known_alignment(raw, base)
        known_df.to_csv(CSV_DIR / "deviation_known_alignment.csv", index=False, encoding="utf-8-sig")
    report(df, raw, cal, new_df, known_df)
    print(f"\n저장: {CSV_DIR / 'deviation.csv'}, {CSV_DIR / 'deviation_patient.csv'}"
          + (f", {CSV_DIR / 'deviation_new_subject.csv'}" if new_df is not None else "")
          + (f", {DEV_OVERLAY_DIR}/" if args.overlay else ""))


if __name__ == "__main__":
    main()
