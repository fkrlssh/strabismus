"""각막 점반사 묶음(constellation) 정합 — NCC 정합과 다른 두 번째 추정기 (실험용, 채택 안 함: README §14).

원리:
  - 같은 광원들은 두 각막에 같은 배치의 작은 점으로 맺힌다(각막 볼록거울, 초점거리 ≈3.9mm).
  - 두 눈의 점 배치를 '평행이동만'으로 맞춘다. 이동량 T(mm, 홍채 중심 기준, 얼굴 좌표) = OS 위치 − OD 위치.
  - 안경 렌즈 반사: 렌즈 곡률반경이 각막보다 10–60배 커서 같은 광원의 상이 훨씬 크고 넓게 퍼진다 → 작은 점·각막 안
    평행이동 일치 조건에 잘 안 맞는다. AR 코팅 반사는 색이 있다(눈물막 반사는 광원 색 그대로).
  - 채택 기준은 a contrario(우연히 이만큼 맞을 기대 횟수 NFA)로 정한다. 데이터로 맞춘 임계값이 아니다.
"""
import math
import numpy as np
import cv2
from scipy.ndimage import maximum_filter, gaussian_laplace, gaussian_filter, label

HVID_MM = 11.7

P = dict(
    step_mm=0.04,        # 재표본 간격 (화소 0.03–0.15mm 보다 촘촘)
    half_mm=6.4,         # NCC 와 같은 창
    r_frac=0.9,          # 각막윤부 경계 제외 (NCC 와 같음)
    bg_mm=1.2,           # 배경 중앙값 창 (NCC 작은 척도와 같음)
    scales_mm=(0.06, 0.10, 0.16),   # 점 반경 ≈ σ√2 = 0.08–0.23mm
    snr=6.0,             # 점 밝기 ≥ 6 × 고주파 잡음 SD
    min_contrast=12.0,   # 그리고 8bit 12 이상 (JPEG 블록 잡음 위)
    max_diam_mm=0.8,     # 이보다 큰 반사(창문 등)는 NCC 몫
    max_elong=4.0,       # 긴축/짧은축 > 4 → 선(속눈썹). 막대 조명 반사(3:1 안팎)는 남긴다
    lid_mm=0.25,         # 안검열 경계에서 이 거리 안의 점은 뺀다(속눈썹·눈물띠 반사)
    scale_err=0.05,      # 눈별 척도(홍채 반경) 오차 → 위치 오차 = 5% × 홍채 중심 거리
    sep_mm=0.2,          # 점 사이 최소 간격
    tol_mm=0.10,         # 두 눈 배치의 물리적 차이(광원 거리별 시차) 허용 + 화소 오차(아래 tol())
    tmax_mm=3.0,         # NCC 탐색 범위와 같음
    nfa_eps=0.01,        # 우연 일치 기대 횟수 < 0.01 이면 채택
    min_inliers=2,       # 점 1쌍은 검증 불가 → 2쌍 이상
    max_chroma=0.35,     # (안경일 때만) 배경을 뺀 점 색의 (max−min)/max
)


def tol(ppm, p=P):
    """두 점 위치 차의 허용 오차(mm): 물리 허용 + 점 중심 오차(눈당 ≈1px)의 차 √2px."""
    return math.hypot(p["tol_mm"], math.sqrt(2) / ppm)


def sample(img_bgr, e, R, p=P):
    step, half = p["step_mm"], p["half_mm"]
    g = np.arange(-half, half + 1e-9, step)
    U, V = np.meshgrid(g, g)
    (c, r) = e["iris"]
    ppm = 2 * r / HVID_MM
    pts = np.asarray(c)[None, None, :] + ppm * (U[..., None] * R[0] + V[..., None] * R[1])
    mx, my = pts[..., 0].astype(np.float32), pts[..., 1].astype(np.float32)
    bgr = cv2.remap(img_bgr, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    em = np.zeros(img_bgr.shape[:2], np.uint8)
    cv2.fillPoly(em, [np.round(e["eye"]).astype(np.int32)], 1)
    em = cv2.erode(em, np.ones((3, 3), np.uint8))
    inside = cv2.remap(em, mx, my, cv2.INTER_NEAREST) > 0
    valid = inside & (np.hypot(U, V) * ppm <= p["r_frac"] * r)
    return bgr, valid, g, ppm


def detect(img_bgr, e, R, glasses=False, p=P):
    bgr, valid, g, ppm = sample(img_bgr, e, R, p)
    step = p["step_mm"]
    v = bgr.max(axis=2)
    if valid.sum() < 50:
        return [], valid, ppm
    fill = np.median(v[valid])
    v2 = np.where(valid, v, fill)
    k = 2 * int(round(p["bg_mm"] / step)) + 1
    bg = cv2.medianBlur(np.clip(v2, 0, 255).astype(np.uint8), k).astype(np.float32)
    hp = v2 - bg
    hpv = hp[valid]
    noise = 1.4826 * float(np.median(np.abs(hpv - np.median(hpv)))) + 1e-6
    # 다척도 정규화 LoG (밝은 점 → 양수)
    resp = np.max(np.stack([-(s / step) ** 2 * gaussian_laplace(hp, s / step) for s in p["scales_mm"]]), axis=0)
    best_s = np.argmax(np.stack([-(s / step) ** 2 * gaussian_laplace(hp, s / step) for s in p["scales_mm"]]), axis=0)
    resp[~valid] = 0
    w = 2 * int(round(p["sep_mm"] / step)) + 1
    hps = gaussian_filter(hp, 0.5)
    dist = cv2.distanceTransform(valid.astype(np.uint8), cv2.DIST_L2, 5) * step   # 유효영역 경계까지 거리(mm)
    inside_em = valid
    pk = (resp == maximum_filter(resp, size=w)) & valid & (hps >= max(p["snr"] * noise, p["min_contrast"]))
    pk &= dist >= p["lid_mm"]
    bg_bgr = np.stack([cv2.medianBlur(np.clip(np.where(valid, bgr[..., i], np.median(bgr[..., i][valid])), 0, 255)
                                      .astype(np.uint8), k).astype(np.float32) for i in range(3)], axis=-1)
    blobs = []
    for iy, ix in zip(*np.nonzero(pk)):
        s = p["scales_mm"][best_s[iy, ix]] / step
        rad = int(math.ceil(2.5 * s)) + 1
        y0, y1, x0, x1 = max(0, iy - rad), min(hp.shape[0], iy + rad + 1), max(0, ix - rad), min(hp.shape[1], ix + rad + 1)
        win = np.clip(hp[y0:y1, x0:x1], 0, None) * valid[y0:y1, x0:x1]
        # 반치폭 영역 (최댓값 화소와 이어진 것)
        half_m = win >= 0.5 * hps[iy, ix]
        lab, _ = label(half_m)
        l0 = lab[iy - y0, ix - x0]
        if l0 == 0:
            continue
        reg = lab == l0
        diam = 2 * math.sqrt(reg.sum() / math.pi) * step
        if diam > p["max_diam_mm"]:
            continue
        if reg.any() and (reg[0, :].any() or reg[-1, :].any() or reg[:, 0].any() or reg[:, -1].any()):
            continue                                   # 창보다 큰 구조의 일부
        wv = win * reg
        if wv.sum() <= 0:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1]
        cy, cx = float((wv * yy).sum() / wv.sum()), float((wv * xx).sum() / wv.sum())
        # 길쭉함 (반치폭 영역의 2차 모멘트)
        dy, dx = yy[reg] - cy, xx[reg] - cx
        cov = np.cov(np.stack([dx, dy])) if reg.sum() >= 3 else np.eye(2)
        ev = np.sort(np.linalg.eigvalsh(cov))
        elong = math.sqrt(ev[1] / max(ev[0], 1e-6)) if reg.sum() >= 3 else 1.0
        if elong > p["max_elong"]:
            continue
        col = (bgr[y0:y1, x0:x1][reg] - bg_bgr[y0:y1, x0:x1][reg]).mean(axis=0)
        col = np.clip(col, 0, None)
        chroma = float((col.max() - col.min()) / max(col.max(), 1e-6))
        if glasses and chroma > p["max_chroma"]:
            continue
        blobs.append(dict(x=g[0] + cx * step, y=g[0] + cy * step, amp=float(hps[iy, ix]), snr=float(hps[iy, ix] / noise),
                          diam=diam, elong=elong, chroma=chroma))
    return blobs, valid, ppm


def _inside(valid, g, x, y, step):
    ix, iy = int(round((x - g[0]) / step)), int(round((y - g[0]) / step))
    return 0 <= iy < valid.shape[0] and 0 <= ix < valid.shape[1] and bool(valid[iy, ix])


def _binom_tail(n, p, k):
    """P(X ≥ k), X ~ Bin(n, p)."""
    if k <= 0:
        return 1.0
    if n < k:
        return 0.0
    return float(sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k, n + 1)))


def match(b1, v1, b2, v2, ppm, p=P, v_check=None):
    """b1 = OD 점들, b2 = OS 점들. → dict(ok, tx, ty, k, nfa, k2, nfa2, n1, n2, reason)."""
    step = p["step_mm"]
    g = np.arange(-p["half_mm"], p["half_mm"] + 1e-9, step)
    d = tol(ppm, p)
    A = float(v2.sum()) * step * step
    n1, n2 = len(b1), len(b2)
    out = dict(ok=0, n1=n1, n2=n2, tol=round(d, 3))
    if n1 < p["min_inliers"] or n2 < p["min_inliers"]:
        out["reason"] = f"점 부족({n1}/{n2})"
        return out
    P1 = np.array([[b["x"], b["y"]] for b in b1])
    P2 = np.array([[b["x"], b["y"]] for b in b2])
    hyps = []
    for i in range(n1):
        for j in range(n2):
            T = P2[j] - P1[i]
            if np.hypot(*T) > p["tmax_mm"]:
                continue
            if v_check is not None and not v_check(T):
                continue
            # 일대일 탐욕 정합
            D = np.linalg.norm(P1[:, None, :] + T[None, None, :] - P2[None, :, :], axis=2)
            used1, used2, pairs = set(), set(), []
            for a, b in sorted(zip(*np.nonzero(D <= d)), key=lambda ab: D[ab]):
                if a in used1 or b in used2:
                    continue
                used1.add(a); used2.add(b); pairs.append((a, b))
            if not pairs:
                continue
            Tr = np.mean([P2[b] - P1[a] for a, b in pairs], axis=0)
            # 짝이 될 수 있는 점 수(이동 후 상대 눈의 유효 영역 안)
            m1 = sum(_inside(v2, g, *(P1[a] + Tr), step) for a in range(n1))
            m2 = sum(_inside(v1, g, *(P2[b] - Tr), step) for b in range(n2))
            k = len(pairs)
            pc = min(1.0, max(m2 - 1, 0) * math.pi * d * d / max(A, 1e-6))
            nfa = n1 * n2 * _binom_tail(max(m1 - 1, 0), pc, k - 1)
            res = float(np.sqrt(np.mean([np.sum((P2[b] - P1[a] - Tr) ** 2) for a, b in pairs])))
            hyps.append(dict(tx=float(Tr[0]), ty=float(Tr[1]), k=k, nfa=nfa, res=res, m1=m1, m2=m2))
    if not hyps:
        out["reason"] = "후보 없음"
        return out
    hyps.sort(key=lambda h: (h["nfa"], -h["k"], h["res"]))
    best = hyps[0]
    others = [h for h in hyps if math.hypot(h["tx"] - best["tx"], h["ty"] - best["ty"]) > 3 * d]
    sec = others[0] if others else dict(k=0, nfa=float("inf"), tx=np.nan, ty=np.nan)
    out.update(tx=round(best["tx"], 3), ty=round(best["ty"], 3), k=best["k"], nfa=best["nfa"], res=round(best["res"], 3),
               k2=sec["k"], nfa2=sec["nfa"], tx2=sec["tx"], ty2=sec["ty"])
    why = []
    if best["k"] < p["min_inliers"]:
        why.append("짝 1쌍")
    if best["nfa"] >= p["nfa_eps"]:
        why.append("우연 일치 가능")
    if sec["nfa"] < p["nfa_eps"]:
        why.append("다른 이동도 유의(반복 배치)")
    out["ok"] = int(not why)
    out["reason"] = ";".join(why)
    return out


def support(b1, v1, b2, v2, ppm, T, p=P):
    """주어진 이동 T 에서 점 짝이 몇 개 맞는가와, 우연히 그만큼 맞을 확률(NFA, T 는 밖에서 정해졌으므로 검정 1회).

    허용 오차 = hypot(물리 0.10mm, 화소 √2/ppm, 척도 5% × 홍채 중심 거리).
    """
    step = p["step_mm"]
    g = np.arange(-p["half_mm"], p["half_mm"] + 1e-9, step)
    if not b1 or not b2:
        return dict(k=0, nfa=1.0, m1=0, m2=0)
    P1 = np.array([[b["x"], b["y"]] for b in b1]); P2 = np.array([[b["x"], b["y"]] for b in b2])
    T = np.asarray(T, float)
    rho = np.linalg.norm(P1, axis=1)
    d_i = np.sqrt(p["tol_mm"] ** 2 + 2 / ppm ** 2 + (p["scale_err"] * rho) ** 2)
    D = np.linalg.norm(P1[:, None, :] + T[None, None, :] - P2[None, :, :], axis=2)
    used1, used2, pairs = set(), set(), []
    for a, b in sorted(zip(*np.nonzero(D <= d_i[:, None])), key=lambda ab: D[ab]):
        if a in used1 or b in used2:
            continue
        used1.add(a); used2.add(b); pairs.append((int(a), int(b)))
    m1 = [a for a in range(len(P1)) if _inside(v2, g, *(P1[a] + T), step)]
    m2 = sum(_inside(v1, g, *(P2[b] - T), step) for b in range(len(P2)))
    A = float(v2.sum()) * step * step
    # OD 점 a 하나가 우연히 OS 점 (m2 개 중 하나) 의 허용원 안에 들 확률
    pc = [min(1.0, m2 * math.pi * d_i[a] ** 2 / max(A, 1e-6)) for a in m1]
    pbar = float(np.mean(pc)) if pc else 0.0
    nfa = _binom_tail(len(m1), pbar, len(pairs)) if pairs else 1.0
    return dict(k=len(pairs), nfa=nfa, m1=len(m1), m2=int(m2), pbar=round(pbar, 3))
