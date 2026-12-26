"""검증 보고서: 데이터 추가 없이 할 수 있는 검증을 한 곳에서 다시 계산한다 (README §13).

1. 판정 (새 사람 = LOPO 보정 + 환자 편향 보정 없음): 사진·환자 단위 민감도/특이도와 Wilson 95% 구간
2. 크기 일치도 (정렬 상태를 아는 사진, 기하만 vs 진값): 반복측정 Bland–Altman(Bland & Altman 2007), MAE, RMSE, ±5/±10Δ 비율
3. 반복성 (같은 사람 사진 간): 합동 개인 내 SD(Sw)와 χ² 95% 구간, 반복성 계수 RC = 2.77·Sw
4. 물리 상수·사전분포와 문헌 값 대조 + 사전–데이터 충돌 검사
5. (--sensitivity) 상수를 문헌 범위 안에서 바꿨을 때 LOPO 결과 (보정은 그 상수로 다시)

입력: data/csv/deviation_new_subject.csv, deviation_known_alignment.csv, data/deviation_calibration.json
      (먼저 `python scripts/deviation.py --calibrate`)
    python scripts/validation_report.py                 # 1–4 (수 초)
    python scripts/validation_report.py --sensitivity   # + 5 (원시 측정 1회 + 조건마다 LOPO, 수 분)
산출: outputs/validation/summary.md
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2, norm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CSV_DIR, ROOT  # noqa: E402
import deviation as dv  # noqa: E402

OUT_DIR = ROOT / "outputs" / "validation"
# PDF 기록 기준 사진 시점 상태 (in-scope, 간헐성 제외). 01 은 사진 시점 상태 '불명'이라 판정 평가에서 뺀다.
TRUTH = {"02": "eso", "11": "exo", "12": "exo", "03": "ortho", "09": "ortho", "10": "ortho"}
EYE_TRUTH = {"02": "OD", "11": "OS", "12": "OD"}        # 02·12 PDF 명시, 11 초기 기록 "좌안 외편위"


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / den, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, mid - half), min(1.0, mid + half)


def frac(k, n):
    lo, hi = wilson(k, n)
    return f"{k}/{n} ({100 * k / n:.0f}%, 95% {100 * lo:.0f}–{100 * hi:.0f}%)" if n else "–"


def pooled_sw(x: pd.Series, g: pd.Series):
    """합동 개인 내 SD, 자유도, χ² 95% 구간."""
    d = pd.DataFrame({"x": x, "g": g}).dropna()
    d = d[d.groupby("g")["x"].transform("size") >= 2]
    if d.empty:
        return None
    ss = float(((d["x"] - d.groupby("g")["x"].transform("mean")) ** 2).sum())
    df = int(len(d) - d["g"].nunique())
    sw = math.sqrt(ss / df)
    lo, hi = sw * math.sqrt(df / chi2.ppf(0.975, df)), sw * math.sqrt(df / chi2.ppf(0.025, df))
    return sw, df, lo, hi, d["g"].nunique()


def ba_repeated(diff: pd.Series, g: pd.Series):
    """Bland & Altman (2007) 반복측정(사람마다 진값이 바뀌는 경우): 일원분산분석으로 사람 간·사람 내 분산을 나눠 LoA 계산.
    LoA 의 95% 구간은 사람 수(n)를 표본 크기로 쓰는 근사 SE = σ·sqrt(1/n + 1.96²/(2(n−1))) (보수적)."""
    d = pd.DataFrame({"d": diff, "g": g}).dropna()
    m = d.groupby("g")["d"].agg(["mean", "size"])
    n, N = len(m), len(d)
    msw = float(((d["d"] - d.groupby("g")["d"].transform("mean")) ** 2).sum()) / (N - n)
    msb = float((m["size"] * (m["mean"] - d["d"].mean()) ** 2).sum()) / (n - 1)
    lam = (N ** 2 - float((m["size"] ** 2).sum())) / ((n - 1) * N)
    s2b = max(0.0, (msb - msw) / lam)
    sd = math.sqrt(s2b + msw)
    bias = float(d["d"].mean())
    se = sd * math.sqrt(1 / n + 1.96 ** 2 / (2 * (n - 1)))
    return dict(bias=bias, sd=sd, lo=bias - 1.96 * sd, hi=bias + 1.96 * sd, se_loa=se, n=n, N=N,
                sb=math.sqrt(s2b), sw=math.sqrt(msw))


# ============================================================ 1. 판정
def section_decision(ns: pd.DataFrame, cal: dict):
    t = ns[(ns["in_scope"] == 1) & (ns["dev_ok"] == 1) & ns["patient_id"].isin(TRUTH)].copy()
    t["truth"] = t["patient_id"].map(TRUTH)
    t["dev_h_eye"] = t["dev_h_eye"].fillna("")            # CSV 의 빈 칸(판정 보류)은 NaN 으로 읽힌다
    strab, norm_ = t[t["truth"] != "ortho"], t[t["truth"] == "ortho"]
    se_k = int((strab["dev_h_type"] != "ortho").sum())
    sp_k = int((norm_["dev_h_type"] == "ortho").sum())
    typ = strab[strab["dev_h_type"] != "ortho"]
    typ_k = int((typ["dev_h_type"] == typ["truth"]).sum())
    eye = typ[typ["dev_h_type"] == typ["truth"]]
    eye_k = int((eye["dev_h_eye"] == eye["patient_id"].map(EYE_TRUTH)).sum())
    eye_called = int((eye["dev_h_eye"] != "").sum())
    # 환자 단위: 사진 H 중앙값으로 판정 (경계는 사진 판정과 같은 normal_h_pd)
    pm = t.groupby("patient_id").agg(H=("dev_h_pd", "median"), truth=("truth", "first"), n=("image_id", "size"))
    thr = float(cal["normal_h_pd"])
    pm["call"] = np.where(pm["H"].abs() < thr, "ortho", np.where(pm["H"] > 0, "exo", "eso"))
    ps, pn = pm[pm["truth"] != "ortho"], pm[pm["truth"] == "ortho"]
    L = ["### 1. 판정 — 새 사람 조건 (그 환자를 뺀 보정, 환자 편향 보정 없음)", "",
         f"대상: PDF로 사진 시점 상태를 아는 환자 {len(pm)}명 / 사진 {len(t)}장 (사시 {', '.join(sorted(ps.index))}; "
         f"정렬 {', '.join(sorted(pn.index))}). 01(사진 시점 불명)·간헐성(04–08)은 뺀다.", "",
         "| 지표 | 사진 단위 | 환자 단위 (사진 H 중앙값) |", "|---|---|---|",
         f"| 민감도 (사시를 사시로) | {frac(se_k, len(strab))} | {frac(int((ps['call'] != 'ortho').sum()), len(ps))} |",
         f"| 특이도 (정렬을 정상범위로) | {frac(sp_k, len(norm_))} | {frac(int((pn['call'] == 'ortho').sum()), len(pn))} |",
         f"| 유형(내/외) 일치, 사시로 잡힌 것 중 | {frac(typ_k, len(typ))} | "
         f"{frac(int((ps['call'] == ps['truth']).sum()), int((ps['call'] != 'ortho').sum()))} |",
         f"| 편위안 일치, 유형이 맞은 것 중 | {frac(eye_k, len(eye))} (판정 보류 {len(eye) - eye_called}장) | – |", "",
         "환자별: " + ", ".join(f"{p} {r.H:+.0f}Δ({r.call}, {r.n}장)" for p, r in pm.iterrows()), "",
         "사진끼리는 같은 환자라 독립이 아니다. 실제 표본 크기는 환자 수이고, 그래서 구간이 넓다.", ""]
    return L


# ============================================================ 2. 크기
def section_magnitude(ka: pd.DataFrame):
    L = ["### 2. 크기 일치도 — 정렬 상태를 아는 사진 (기하만, LOPO, 진값 = 반사 R 또는 기준 환자 0)", ""]
    if ka.empty:
        return L + ["(자료 없음)", ""]
    L += ["| 추정 | 사진/환자 | 평균 차(치우침) | MAE | RMSE | ±5Δ 안 | ±10Δ 안 | 반복측정 95% LoA | LoA 끝 95% 구간(±) | 사람 간 / 사람 내 SD |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for col, name in (("S_only", "S 단독"), ("model", "S+D 가설 결합")):
        e = ka[col] - ka["truth"]
        b = ba_repeated(e, ka["patient_id"])
        L.append(f"| {name} | {b['N']}/{b['n']} | {e.mean():+.1f}Δ | {e.abs().mean():.1f}Δ | {math.sqrt((e ** 2).mean()):.1f}Δ | "
                 f"{int((e.abs() <= 5).sum())}/{len(e)} | {int((e.abs() <= 10).sum())}/{len(e)} | "
                 f"{b['lo']:+.1f} ~ {b['hi']:+.1f}Δ | {1.96 * b['se_loa']:.1f}Δ | {b['sb']:.1f} / {b['sw']:.1f}Δ |")
    z = (ka["model"] - ka["truth"]) / ka["model_sigma"]
    L += ["", f"모형이 낸 σ 로 표준화한 오차 z: SD {z.std(ddof=1):.2f} (1 이면 σ 가 정직), |z|≤2 {int((z.abs() <= 2).sum())}/{len(z)}. "
          "진값 R 에도 반사 잡음(σ_R)이 있어 오차가 그만큼 부풀려져 있으므로, 실제로 σ 가 과대한 정도는 이 값보다 더 크다. "
          "진값의 폭이 좁다(대부분 −10~+15Δ): 큰 편위의 크기 정확도는 이 표로 알 수 없고 팬텀(§13.4)으로 본다.", ""]
    return L


# ============================================================ 3. 반복성
def section_repeat(ns: pd.DataFrame):
    t = ns[(ns["in_scope"] == 1) & (ns["dev_ok"] == 1)]
    L = ["### 3. 반복성 — 같은 사람 사진 간 (새 사람 조건 출력)", "",
         "| 값 | 사람 / 자유도 | Sw | Sw 95% 구간 | 반복성 계수 RC = 2.77·Sw |", "|---|---|---|---|---|"]
    for col, name in (("dev_h_pd", "H (최종 수평)"), ("dev_h_canthal_pd", "S (기하 합)"), ("dev_h_asym_pd", "D (양안 차)"),
                      ("dev_h_reflex_pd", "R (반사법)"), ("dev_v_pd", "V (수직)")):
        r = pooled_sw(pd.to_numeric(t[col], errors="coerce"), t["patient_id"])
        if r:
            sw, df, lo, hi, ng = r
            L.append(f"| {name} | {ng} / {df} | {sw:.1f}Δ | {lo:.1f}–{hi:.1f}Δ | {2.77 * sw:.1f}Δ |")
    sr = pd.to_numeric(t["dev_h_canthal_pd"], errors="coerce") - pd.to_numeric(t["dev_h_reflex_pd"], errors="coerce")
    r = pooled_sw(sr, t["patient_id"])
    if r:
        L.append(f"| S − R (진값 변동이 빠진 기하 잡음) | {r[4]} / {r[1]} | {r[0]:.1f}Δ | {r[2]:.1f}–{r[3]:.1f}Δ | {2.77 * r[0]:.1f}Δ |")
    L += ["", "H·S·D·R 의 Sw 에는 측정 잡음과 함께 **사진마다 실제로 달라진 눈 위치**가 들어 있다(사진 대부분이 01 의 것이고, "
          "01 의 반사값은 사진마다 SD 약 7Δ 로 움직인다). 같은 순간을 두 번 찍은 반복 사진이 없어서 순수 측정 반복성은 S − R 로만 볼 수 있다.", ""]
    return L


# ============================================================ 4. 상수·문헌
def section_constants(cal: dict):
    cf = cal.get("calibrated_from") or {}
    pr = cf.get("sigma_anat_h_prior") or {}
    K, HR = cal["limbal_pd_per_mm"], cal["hirschberg_pd_per_mm"]
    rows = [
        ("Hirschberg 비 HR (Δ/mm)", f"{HR:g} (고정, 이전 21)", "일본 소아 19.9±1.9 (Hasebe 1998, 생체계측 n=131); 비디오 21.8±2.1 (Hasebe 1995); "
         "성인 사진 19.3±1.8 (Pundlik 2019); 서양 성인 22–23", "동아시아 소아 문헌 값을 그대로 씀. 17–25 에서 판정 불변(§5)"),
        ("각막윤부 이동 환산 K (Δ/mm)", f"{K:g} (고정, 이전 10)", "100/(회전중심–홍채면 거리). 회전중심 13.5–15.3mm(성인, Ohlendorf 2022), "
         "소아 안축장 보정 → 8.4–9.8; 모형안 8.7 (Barry 1999)", "문헌 범위 중앙(회전중심 13.0–14.7mm − 홍채면 3.0mm). 8.4–10 에서 판정 불변(§5)"),
        ("반사 기준 h0 (Δ, 양안 합)", f"{cal['reflex_h0_pd']:g} (보정)", "중국 소아 반사–동공중심 0.20mm 코쪽(Ye 2024, n=219) × 2눈 × 20Δ/mm ≈ 8; "
         "한국 소아 λ 4.4±2.2° (Sung 2015)", "일치"),
        ("반사 잡음 σ_R (Δ)", f"{cal['sigma_reflex_h_pd']:g} (보정)", "κ 사람 간 SD 0.22mm/눈(Ye 2024), 양안 상관 0.9(Schaeffel 2002) "
         "→ 양안 합 SD ≈ 8.6", "일치 (우리 값에는 사진 잡음 포함)"),
        ("사람 간 S 편향 σ_anat (Δ)", f"{cal['sigma_anat_h_pd']:g} (사후)", "같은 나이 (IPD−내안각간거리) SD 1.8–2.3mm (Wei 2019) → K×2.0mm",
         f"사전 {pr.get('prior_pd', '–')}Δ(ν0={pr.get('nu0', '–')}) + 데이터 {pr.get('data_pd', '–')}Δ(ν={pr.get('nu', '–')}); "
         f"충돌 검사 p = {pr.get('conflict_p', '–')}"),
        ("척도 HVID (mm)", "11.7 (고정)", "중국 소아 WTW 11.97±0.44 (Tang 2024), 11.68±0.41 (Ye 2024); 4세 이후 나이 무관 (Jiang 2017, n=5970); "
         "사진 홍채 지름 성인 11.3–11.6", "범위 안. ±0.4mm(3.5%) 는 양안 공통 척도 오차 ≈ S 의 3.5%"),
        ("a0 나이 기울기 (mm/년, 한 눈)", f"Wei 곡선 × {cal.get('a0_age_scale', 1):g} ± {cal.get('a0_age_scale_sd', 0):g}",
         "Wei 2019 3–12세 0.33; AAF(같은 측정 경로, 홍채 7–8px) 0.09–0.26; 우리 보정 환자 5명 0.22±0.12",
         f"기준 나이 {cal.get('a0_ref_age')}세의 a0 = {cal['medial_a0_mm']}mm (보정)"),
    ]
    L = ["### 4. 물리 상수·사전분포 — 문헌 대조", "", "| 항목 | 우리 값 | 문헌 (동아시아 소아 우선) | 판단 |", "|---|---|---|---|"]
    L += [f"| {a} | {b} | {c} | {d} |" for a, b, c, d in rows]
    L += ["", "충돌 검사: 사전 σ 가 맞다면 ν·s²/σ0² ~ χ²(ν). 양쪽 p 가 작으면(<0.05) 문헌 사전과 우리 자료가 어긋난다는 뜻이라 사전을 쓰지 않는다.", ""]
    return L


# ============================================================ 5. 민감도
SENS = [("현행 (HR 19.9, K 9.3)", {}),
        ("이전 상수 HR 21, K 10", {"hirschberg_pd_per_mm": 21.0, "limbal_pd_per_mm": 10.0}),
        ("HR 17", {"hirschberg_pd_per_mm": 17.0}), ("HR 23", {"hirschberg_pd_per_mm": 23.0}),
        ("HR 25 (문헌 밖)", {"hirschberg_pd_per_mm": 25.0}),
        ("K 8.4 (문헌 하단)", {"limbal_pd_per_mm": 8.4}), ("K 10 (문헌 상단)", {"limbal_pd_per_mm": 10.0}),
        ("K 11.5 (문헌 밖)", {"limbal_pd_per_mm": 11.5}),
        ("a0 나이 보정 끔 (사전 2.3mm: 9–15세 나이 차 포함)", {"a0_age_adjust": False, "prior_sigma_anat_h_mm": 2.3}),
        ("나이 λ = 1.0 (Wei 그대로)", {"a0_age_scale": 1.0}), ("나이 λ = 0.5", {"a0_age_scale": 0.5}),
        ("σ_anat 사전 끔 (소표본 계수만)", {"prior_sigma_anat_h_nu": 0}), ("σ_anat 사전 ν0 = 8", {"prior_sigma_anat_h_nu": 8}),
        ("반사 기준 h0 ±3Δ 는 보정값이라 생략", None)]


def section_sensitivity():
    base0 = json.loads(json.dumps(dv.DEFAULT_CAL))
    raw = dv.raw_all(base0)
    L = ["### 5. 민감도 — 상수를 문헌 범위 안에서 바꿨을 때 (보정은 그 상수로 다시, LOPO)", "",
         "| 조건 | 판정 16장 | 틀린 사진 | 정렬 환자 최대 |H| | 02 / 11 / 12 H 중앙값 | 정렬 아는 사진 RMSE (모형 / S 단독) |",
         "|---|---|---|---|---|---|"]
    for name, extra in SENS:
        if extra is None:
            continue
        base = {**base0, **extra}
        ns = dv.evaluate_new_subject(raw, base)
        ka = dv.evaluate_known_alignment(raw, base)
        t = ns[(ns["in_scope"] == 1) & (ns["dev_ok"] == 1) & ns["patient_id"].isin(TRUTH)]
        hit = t["dev_h_type"] == t["patient_id"].map(TRUTH)
        miss = ", ".join(f"{r.image_id[:5]}({r.dev_h_pd:+.0f})" for r in t[~hit].itertuples()) or "–"
        nm = t[t["patient_id"].map(TRUTH) == "ortho"]
        med = t.groupby("patient_id")["dev_h_pd"].median()
        e, eS = ka["model"] - ka["truth"], ka["S_only"] - ka["truth"]
        L.append(f"| {name} | {int(hit.sum())}/{len(t)} | {miss} | {nm['dev_h_pd'].abs().max():.0f}Δ | "
                 f"{med.get('02', np.nan):+.0f} / {med.get('11', np.nan):+.0f} / {med.get('12', np.nan):+.0f} | "
                 f"{math.sqrt((e ** 2).mean()):.1f} / {math.sqrt((eS ** 2).mean()):.1f}Δ |")
        print(f"  {name} 완료", flush=True)
    L += ["", "판정이 한두 상수값에만 맞춰져 있다면 문헌 범위 안의 작은 변화에도 결과가 무너진다. "
          "'틀린 사진' 열이 비어 있는 조건은 판정이 그대로이고, 크기(02/11/12 중앙값)는 상수 비율만큼 바뀐다.", ""]
    return L


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sensitivity", action="store_true")
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ns = pd.read_csv(CSV_DIR / "deviation_new_subject.csv", encoding="utf-8-sig", dtype={"patient_id": str})
    ka = pd.read_csv(CSV_DIR / "deviation_known_alignment.csv", encoding="utf-8-sig", dtype={"patient_id": str})
    cal = dv.load_cal()
    L = ["## 검증 보고서 (데이터 추가 없이)", "",
         f"보정: a0 {cal['medial_a0_mm']}mm(기준 {cal.get('a0_ref_age')}세), σ_anat {cal['sigma_anat_h_pd']}Δ, "
         f"σ_R {cal['sigma_reflex_h_pd']}Δ, HR {cal['hirschberg_pd_per_mm']}, K {cal['limbal_pd_per_mm']}, "
         f"수평 판정 규칙 {cal.get('h_decision', 'mixture')}", ""]
    L += section_decision(ns, cal) + section_magnitude(ka) + section_repeat(ns) + section_constants(cal)
    if args.sensitivity:
        L += section_sensitivity()
    L += ["보고 지침 대조(STARD 2015·GRRAS)는 README §13.6, 남은 한계는 §13.7 에 정리했다."]
    (OUT_DIR / "summary.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
