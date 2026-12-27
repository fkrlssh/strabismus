"""3단계 (strabismus 환경): 홍채 원 교체 → 기존과 같은 보정·판정·팬텀 평가. 기존(SAM)과 하이브리드를 같은 코드로 비교.

→ work/result.json, 결과.md
"""
from __future__ import annotations

import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))
from common import LABELME_DIR, SIDES, imread, load_json, parse_labelme, save_json  # noqa: E402
import deviation as dv  # noqa: E402
import phantom_check as pc  # noqa: E402
from validation_report import TRUTH, wilson  # noqa: E402

WORK = HERE / "work"
HYB_DIR = WORK / "labels_hybrid"
MIX = pc.RULES["mixture"]


def replace_iris(js, r):
    """팀원 측정이 ok 이면 두 눈의 홍채 원을 바꾼다. 실패면 그대로(기존 SAM)."""
    if not r or r.get("status") != "ok":
        return js, False
    j = copy.deepcopy(js)
    seen = set()
    for sh in j.get("shapes", []):
        part, _, side = sh["label"].rpartition("_")
        if part == "iris" and side in SIDES:
            cx, cy, rad = r[side]
            sh["points"], sh["shape_type"] = [[cx, cy], [cx + rad, cy]], "circle"
            seen.add(side)
    for side in set(SIDES) - seen:
        cx, cy, rad = r[side]
        j["shapes"].append(dict(label=f"iris_{side}", points=[[cx, cy], [cx + rad, cy]], shape_type="circle",
                                group_id=None, description="hybrid", flags={}))
    return j, True


def iris_shift_mm(js_a, js_b):
    """두 라벨의 홍채 중심 차이 (mm, 양안 공통 척도)."""
    a, b = parse_labelme(js_a)["eyes"], parse_labelme(js_b)["eyes"]
    ppm = dv.binocular_scale(a)
    return [float(np.linalg.norm(np.asarray(b[s]["iris"][0]) - a[s]["iris"][0]) / ppm) for s in SIDES]


# ------------------------------------------------------------------ 실제 사진
def real_eval(raw, base):
    new = dv.evaluate_new_subject(raw, base)
    known = dv.evaluate_known_alignment(raw, base)
    t = new[(new["in_scope"] == 1) & (new["dev_ok"] == 1) & new["patient_id"].isin(TRUTH)].copy()
    t["truth"] = t["patient_id"].map(TRUTH)
    st, nm = t[t.truth != "ortho"], t[t.truth == "ortho"]
    e = known["model"] - known["truth"]
    return dict(
        sens=(int((st.dev_h_type != "ortho").sum()), len(st)),
        type=(int((st.dev_h_type == st.truth).sum()), len(st)),
        spec=(int((nm.dev_h_type == "ortho").sum()), len(nm)),
        wrong=t.loc[(t.dev_h_type != t.truth), "image_id"].tolist(),
        H={r.image_id: round(float(r.dev_h_pd), 1) for r in t.itertuples()},
        mae=float(e.abs().mean()), rmse=float(np.sqrt((e ** 2).mean())), w10=int((e.abs() <= 10).sum()), n_known=len(e),
        reflex_ok=(int(raw.reg_ok.sum()), len(raw)), dev_ok=(int(raw.dev_ok.sum()), len(raw)))


# ------------------------------------------------------------------ 팬텀
def phantom_eval(raw_meas, raw_truth, base, jm, meta, hybrid):
    cals = {pid: dv.calibrate(raw_meas[raw_meas["patient_id"] != pid], base, verbose_notes=False) for pid in pc.BASE_PICK}
    cals_t = {pid: dv.calibrate(raw_truth[raw_truth["patient_id"] != pid], base, verbose_notes=False) for pid in pc.BASE_PICK}
    rows, n_rep = [], 0
    for m in meta:
        b = raw_truth[raw_truth.image_id == m["image_id"]].iloc[0]
        ct = cals_t[m["patient_id"]]
        base_h = 0.0 if m["patient_id"] != "01" else float(-ct["hirschberg_pd_per_mm"] * b.reg_tx_mm - ct["reflex_h0_pd"])
        axis = None if m["axis"] == "-" else m["axis"]
        tr = pc.truth_of(axis or "h", m["dpd"], m["side"] if axis else "", base_h)
        sim = imread(WORK / "phantom" / f"{m['name']}.png")
        jj = load_json(pc.OUT_DIR / "labels" / f"{m['name']}.json")
        if hybrid:
            jj, rep = replace_iris(jj, jm.get(f"phantom/{m['name']}"))
            n_rep += rep
        cal = cals[m["patient_id"]]
        o = dv.finalize({**dv.raw_measure(jj, sim, cal), "age": m["age"]}, {**cal, **MIX})
        rows.append(dict(name=m["name"], mode=m["mode"], mag=abs(m["dpd"]), hit=o.get("dev_h_type") == tr["true_h_type"],
                         H=o.get("dev_h_pd"), true_h=tr["true_h"], h_type=o.get("dev_h_type")))
    df = pd.DataFrame(rows)
    f, b0 = df[df["mode"] == "fixed"], df[df["mode"] == "base"]
    sens = {int(k): (int(g.hit.sum()), len(g)) for k, g in f.groupby("mag")}
    return dict(sens=sens, total=(int(f.hit.sum()), len(f)), spec=(int((b0.h_type == "ortho").sum()), len(b0)),
                replaced=n_rep, n=len(df), table=df)


def frac(kn):
    k, n = kn
    lo, hi = wilson(k, n)
    return f"{k}/{n} ({100 * k / n:.0f}%, 95% {100 * lo:.0f}–{100 * hi:.0f}%)"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    t0 = time.time()
    jm = json.loads((WORK / "jm_iris.json").read_text(encoding="utf-8"))
    meta = json.loads((WORK / "phantom_meta.json").read_text(encoding="utf-8"))
    base = json.loads(json.dumps(dv.DEFAULT_CAL))

    # 하이브리드 라벨 (실제 사진)
    HYB_DIR.mkdir(exist_ok=True)
    n_rep, shifts = 0, []
    for jp in sorted(LABELME_DIR.glob("*.json")):
        js = load_json(jp)
        jh, rep = replace_iris(js, jm.get(f"real/{jp.stem}"))
        n_rep += rep
        if rep:
            shifts += iris_shift_mm(js, jh)
        save_json(HYB_DIR / jp.name, jh)
    print(f"실제 사진 홍채 교체 {n_rep}/53, 중심 이동 중앙값 {np.median(shifts):.2f}mm (90% {np.quantile(shifts, .9):.2f}mm)")

    raw_b = dv.raw_all(base)
    dv.LABELME_DIR = HYB_DIR
    raw_h = dv.raw_all(base)
    dv.LABELME_DIR = LABELME_DIR
    print(f"측정 완료 {time.time() - t0:.0f}s")

    res = dict(real_replaced=n_rep, iris_shift_mm_median=float(np.median(shifts)),
               iris_shift_mm_p90=float(np.quantile(shifts, .9)))
    res["real_base"], res["real_hyb"] = real_eval(raw_b, base), real_eval(raw_h, base)
    print(f"실제 사진 평가 {time.time() - t0:.0f}s")
    pb = phantom_eval(raw_b, raw_b, base, jm, meta, hybrid=False)
    ph = phantom_eval(raw_h, raw_b, base, jm, meta, hybrid=True)
    print(f"팬텀 평가 {time.time() - t0:.0f}s")
    res["ph_base"] = {k: v for k, v in pb.items() if k != "table"}
    res["ph_hyb"] = {k: v for k, v in ph.items() if k != "table"}
    t_jm = [v["t_s"] for k, v in jm.items() if k.startswith("real/") and "t_s" in v]
    res["jm_t_median_s"] = float(np.median(t_jm[1:]))
    res["jm_status_real"] = pd.Series([v["status"] + "/" + v.get("confidence", "") for k, v in jm.items()
                                       if k.startswith("real/")]).value_counts().to_dict()
    res["jm_status_phantom"] = pd.Series([v["status"] + "/" + v.get("confidence", "") for k, v in jm.items()
                                          if k.startswith("phantom/")]).value_counts().to_dict()
    pd.concat([pb["table"].assign(path="base"), ph["table"].assign(path="hybrid")]).to_csv(
        WORK / "phantom_rows.csv", index=False, encoding="utf-8-sig")

    # 채택 기준 (README, 결과 보기 전에 정함)
    rb, rh, B, Hh = res["real_base"], res["real_hyb"], res["ph_base"], res["ph_hyb"]
    crit = {
        "1 팬텀 자동 경로 유형 일치 합계 상승": Hh["total"][0] > B["total"][0],
        "2 팬텀 바탕 특이도 유지": Hh["spec"][0] >= B["spec"][0],
        "3 실제 16장 새 오류 없음": not (set(rh["wrong"]) - set(rb["wrong"])),
        "4 편위량 MAE 0.5Δ 넘게 악화 없음": rh["mae"] <= rb["mae"] + 0.5,
    }
    res["criteria"] = crit
    res["adopt"] = all(crit.values())
    (WORK / "result.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")

    L = ["# hybrid 결과", "", f"생성 {time.strftime('%Y-%m-%d %H:%M')} · 기준은 README (결과 보기 전에 정함)", "",
         "| 항목 | 기존 (SAM 홍채) | 하이브리드 (팀원 홍채) |", "|---|---|---|"]
    for mag in sorted(B["sens"]):
        L.append(f"| 팬텀 자동 경로 {mag}Δ 유형 일치 | {frac(B['sens'][mag])} | {frac(Hh['sens'][mag])} |")
    L += [f"| 팬텀 자동 경로 합계 | {frac(B['total'])} | {frac(Hh['total'])} |",
          f"| 팬텀 바탕 사진 특이도 | {frac(B['spec'])} | {frac(Hh['spec'])} |",
          f"| 실제 16장 사시 민감도 | {frac(rb['sens'])} | {frac(rh['sens'])} |",
          f"| 실제 16장 정상 특이도 | {frac(rb['spec'])} | {frac(rh['spec'])} |",
          f"| 실제 16장 틀린 사진 | {', '.join(rb['wrong']) or '없음'} | {', '.join(rh['wrong']) or '없음'} |",
          f"| 편위량 24장 MAE / RMSE | {rb['mae']:.1f} / {rb['rmse']:.1f}Δ | {rh['mae']:.1f} / {rh['rmse']:.1f}Δ |",
          f"| 편위량 ±10Δ 안 | {rb['w10']}/{rb['n_known']} | {rh['w10']}/{rh['n_known']} |",
          f"| 반사 정합 성공 | {rb['reflex_ok'][0]}/{rb['reflex_ok'][1]} | {rh['reflex_ok'][0]}/{rh['reflex_ok'][1]} |",
          "", f"- 홍채 교체: 실제 {n_rep}/53장, 팬텀 {Hh['replaced']}/{Hh['n']}장 (나머지는 팀원 측정 실패 → 기존 SAM 유지)",
          f"- 실제 사진 홍채 중심 이동: 중앙값 {res['iris_shift_mm_median']:.2f}mm, 90% {res['iris_shift_mm_p90']:.2f}mm",
          f"- 팀원 홍채 단계 속도 (CPU): 사진당 중앙값 {res['jm_t_median_s']:.2f}s", "", "## 채택 기준", ""]
    L += [f"- {'✅' if v else '❌'} {k}" for k, v in crit.items()]
    L += ["", f"**판정: {'채택 검토' if res['adopt'] else '채택하지 않음'}**"]
    (HERE / "결과.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
