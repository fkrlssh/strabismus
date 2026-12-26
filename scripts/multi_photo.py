"""같은 사람 사진 여러 장 → 수평 판정 1개 (관측값 결합) + 기대 성능 모의.

사진마다 나온 H 를 중앙값으로 묶는 대신, 사진마다의 관측(기하 합 S, 양안 차 D, 반사 R)을 한 모형에 넣는다.
  - S·D 의 사람 간 해부학 편향은 같은 사람의 사진끼리 같다 → 평균해도 줄지 않는다 (σ_anat 그대로).
  - 사진 안 잡음(σ_within)만 √n 으로 준다.
  - 반사 R 은 성공한 사진마다 독립 관측 1개씩 더한다.
판정 규칙(혼합 평균 |H| ≥ 정상범위 경계, 편위안 확률 ≥ eye_prob)과 신뢰도 구간은 사진 1장과 같다(deviation.finalize).

같은 잡음 모형으로 모의하면 README §12.2 기대 성능표와 ±4%p 안에서 같다(simulate_expected).
사진 H 의 중앙값으로 묶으면 3장이어도 20Δ 민감도가 79%에 머물고, 관측값 결합은 92%다.
"""
from __future__ import annotations

import math

import numpy as np

import deviation as dv


def sigma_anat_h(cal: dict, age: float | None) -> float:
    """deviation.finalize 와 같은 사람 간 S 편향 σ (나이 모름·외삽이면 커진다)."""
    K = cal["limbal_pd_per_mm"]
    if bool(cal.get("a0_age_adjust")) and dv._nn(age) is None:
        return math.hypot(cal["sigma_anat_h_pd"], dv.sigma_age_unknown_pd(cal))
    return math.hypot(cal["sigma_anat_h_pd"],
                      2 * K * abs(dv._a0_curve_delta(age, cal)) * cal.get("a0_age_scale_sd", 0.0))


def observations(S: list[float], D: list[float], R: list[float], cal: dict, age: float | None):
    """사진 n 장의 S·D(전부)와 성공한 반사 R 목록 → binocular_estimate 입력."""
    n = len(S)
    s_s = math.hypot(cal["sigma_canthal_within_h_pd"] / math.sqrt(n), sigma_anat_h(cal, age))
    s_d = math.hypot(cal["sigma_asym_within_h_pd"] / math.sqrt(n), cal["sigma_asym_anat_h_pd"])
    obs = [(float(np.mean(S)), s_s, False), (float(np.mean(D)), s_d, True)]
    obs += [(float(r), cal["sigma_reflex_h_pd"], False) for r in R]
    return obs


def decide(obs, cal: dict) -> dict:
    H, sH, p_od, qmin, hyp = dv.binocular_estimate(obs)
    p_cons = dv._chi2_sf(qmin, len(obs) - 1)
    if abs(H) < cal["normal_h_pd"]:
        h_type, eye = "ortho", ""
    else:
        h_type = "exo" if H > 0 else "eso"
        eye = "OD" if p_od >= cal["eye_prob"] else "OS" if p_od <= 1 - cal["eye_prob"] else ""
    t_hi, t_med = cal["conf_sigma_pd"]
    lvl = (2 if sH <= t_hi else 1 if sH <= t_med else 0) - (1 if p_cons < 0.01 else 0)
    return dict(H=H, sigma=sH, deg=dv.pd_to_deg(H), p_od=p_od, type=h_type, eye=eye,
                grade=dv._grade(H, cal["grade_h_pd"]), conf=["low", "medium", "high"][max(0, lvl)],
                consistency_p=p_cons, est_if_od=hyp["OD"][0], est_if_os=hyp["OS"][0])


def combine(outs: list[dict], cal: dict, age: float | None) -> dict | None:
    """deviation.measure_labelme 결과 여러 개(같은 사람) → 결합 판정. 측정 실패 사진은 뺀다."""
    ok = [o for o in outs if o.get("dev_ok")]
    if not ok:
        return None
    S = [o["dev_h_canthal_pd"] for o in ok]
    D = [o["dev_h_asym_pd"] for o in ok]
    R = [o["dev_h_reflex_pd"] for o in ok if dv._nn(o.get("dev_h_reflex_pd")) is not None]
    r = decide(observations(S, D, R, cal, age), cal)
    r.update(n=len(ok), n_reflex=len(R))
    return r


def simulate_expected(cal: dict, n_photos: int, reflex_rate: float, d_list=(0, 15, 20, 30),
                      n_sim: int = 20000, seed: int = 0) -> dict:
    """보정된 잡음 모형으로 새 사람을 모의 → {d: 판정 비율}. d=0 은 정상범위로 본 비율(특이도),
    d>0 은 사시로 본 비율(민감도). 편위안(OD/OS)·방향(내/외)은 반반, 나이는 보정 기준 나이."""
    rng = np.random.default_rng(seed)
    sw, sa = cal["sigma_canthal_within_h_pd"], cal["sigma_anat_h_pd"]
    dw, da = cal["sigma_asym_within_h_pd"], cal["sigma_asym_anat_h_pd"]
    sr, thr = cal["sigma_reflex_h_pd"], cal["normal_h_pd"]
    age = cal.get("a0_ref_age", 11.0)
    res = {}
    for d in d_list:
        hit = 0
        for _ in range(n_sim):
            dd = d * (1 if rng.random() < 0.5 else -1)
            sg = 1 if rng.random() < 0.5 else -1
            bS, bD = rng.normal(0, sa), rng.normal(0, da)
            S = dd + bS + rng.normal(0, sw, n_photos)
            D = sg * dd + bD + rng.normal(0, dw, n_photos)
            ok = rng.random(n_photos) < reflex_rate
            R = (dd + rng.normal(0, sr, n_photos))[ok]
            H = dv.binocular_estimate(observations(list(S), list(D), list(R), cal, age))[0]
            hit += abs(H) >= thr
        res[d] = (1 - hit / n_sim) if d == 0 else hit / n_sim
    return res
