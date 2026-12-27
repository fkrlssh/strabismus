"""2차: 상황별 선택 규칙 (README '2차' 사전 등록대로).

--design : 설계 세트(팬텀 고정 모드 + 바탕 13장)에서 29개 후보를 세고 규칙 하나를 고른다 → work/rule.json
--test   : 고른 규칙만 검증 세트(무작위 모드 156 + 시선 이동 52)와 실제 사진에 적용 → work/result2.json, 결과2.md

눈별로 홍채 '중심'만 팀원 값으로 바꾼다(반지름·척도는 SAM). 팀원 측정 실패면 SAM.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))
sys.path.insert(0, str(HERE))
from common import IMG_DIR, LABELME_DIR, SIDES, imread, load_json, parse_labelme  # noqa: E402
import deviation as dv  # noqa: E402
import phantom_check as pc  # noqa: E402
from evaluate import MIX, frac, real_eval  # noqa: E402

WORK = HERE / "work"
FAMILIES = {"A": [round(0.2 + 0.1 * i, 2) for i in range(11)],      # 어긋남 > t (mm)
            "B": [round(0.1 + 0.1 * i, 2) for i in range(9)],       # 코·귀쪽 호 보임 비율 < t
            "C": [round(0.80 + 0.02 * i, 2) for i in range(9)]}     # SAM iris_fit_iou < t
FAM_NAME = {"A": "어긋남", "B": "가림", "C": "SAM 맞춤 점수"}
NONE = ("base", None)


# ------------------------------------------------------------------ 특징·적용
def _ok(r):
    return bool(r) and r.get("status") == "ok"


def side_arc_vis(e, R):
    """SAM 홍채 원의 코쪽·귀쪽 호(수평 ±35°) 중 안검열 안(가장자리에서 1px 이상)에 보이는 비율의 작은 값."""
    (c, r) = e["iris"]
    poly = np.asarray(e["eye"], np.float32).reshape(-1, 1, 2)
    up = -R[1]

    def frac_(a0, a1):
        th = np.radians(np.linspace(a0, a1, 29))
        pts = np.asarray(c) + r * (np.cos(th)[:, None] * R[0] + np.sin(th)[:, None] * up)
        return float(np.mean([cv2.pointPolygonTest(poly, (float(x), float(y)), True) >= 1.0 for x, y in pts]))
    return min(frac_(-35, 35), frac_(145, 215))


def features(js, r):
    """눈별 특징 {OD: {A, B, C}, OS: ...}. A 는 팀원 측정이 ok 일 때만."""
    E = parse_labelme(js)["eyes"]
    if any(E[s]["eye"] is None or E[s]["iris"] is None for s in SIDES):
        return None
    R, ppm = dv.face_frame(E), dv.binocular_scale(E)
    auto = js.get("auto_label", {}).get("eyes", {})
    out = {}
    for s in SIDES:
        a = float(abs(R[0] @ (np.asarray(r[s][:2], float) - np.asarray(E[s]["iris"][0], float))) / ppm) if _ok(r) else None
        out[s] = dict(A=a, B=side_arc_vis(E[s], R), C=float(auto.get(s, {}).get("iris_fit_iou") or 0.0))
    return out


def use_mask(feat, r, rule):
    """규칙 → 눈별 교체 여부 (OD, OS)."""
    fam, t = rule
    if fam == "base" or feat is None or not _ok(r):
        return (False, False)
    test = {"A": lambda f: f["A"] > t, "B": lambda f: f["B"] < t, "C": lambda f: f["C"] < t}[fam]
    return tuple(bool(test(feat[s])) for s in SIDES)


def apply(js, r, use):
    """use 인 눈의 홍채 중심만 팀원 값으로 (반지름은 SAM 그대로)."""
    if not any(use):
        return js
    j = copy.deepcopy(js)
    for sh in j.get("shapes", []):
        part, _, side = sh["label"].rpartition("_")
        if part == "iris" and side in SIDES and use[SIDES.index(side)]:
            (x0, y0), (x1, y1) = sh["points"][:2]
            rad = math.hypot(x1 - x0, y1 - y0)
            cx, cy = map(float, r[side][:2])
            sh["points"], sh["shape_type"] = [[cx, cy], [cx + rad, cy]], "circle"
    return j


# ------------------------------------------------------------------ 측정 (캐시)
class Bench:
    def __init__(self):
        self.jm = {**json.loads((WORK / "jm_iris.json").read_text(encoding="utf-8")),
                   **json.loads((WORK / "jm_iris2.json").read_text(encoding="utf-8"))}
        self.base = json.loads(json.dumps(dv.DEFAULT_CAL))
        self.raw_b = dv.raw_all(self.base)                         # 기존 실제 사진 측정 (메타 열 포함)
        rk = set()
        self.real = {}
        for jp in sorted(LABELME_DIR.glob("*.json")):
            js = load_json(jp)
            if js.get("flags", {}).get("exclude"):
                continue
            r = self.jm.get(f"real/{jp.stem}")
            self.real[jp.stem] = dict(js=js, r=r, feat=features(js, r))
        for iid in self.real:
            rk |= set(dv.raw_measure(self.real[iid]["js"], None, self.base))
        rk |= {"reg_ok", "reg_reason", "reg_tx_mm", "reg_ty_mm"} | {c for c in self.raw_b.columns if c.startswith("reg_")}
        self.meta_cols = [c for c in self.raw_b.columns if c not in rk]
        self._real_cache, self._ph_cache, self._img = {}, {}, {}
        self.cals_t = {pid: dv.calibrate(self.raw_b[self.raw_b["patient_id"] != pid], self.base, verbose_notes=False)
                       for pid in pc.BASE_PICK}

    # 실제 사진: 규칙 → raw DataFrame (raw_all 과 같은 열)
    def real_raw(self, rule):
        rows, n_sw = [], 0
        for row in self.raw_b.to_dict("records"):
            d = self.real[row["image_id"]]
            use = use_mask(d["feat"], d["r"], rule)
            n_sw += sum(use)
            key = (row["image_id"], use)
            if key not in self._real_cache:
                img = imread(IMG_DIR / f"{row['image_id']}.jpg")
                self._real_cache[key] = dv.raw_measure(apply(d["js"], d["r"], use), img, self.base)
            m = {c: row[c] for c in self.meta_cols}
            rows.append({**m, **self._real_cache[key]})
        return pd.DataFrame(rows).reindex(columns=self.raw_b.columns), n_sw

    def image(self, name):
        if name not in self._img:
            self._img[name] = imread(WORK / "phantom" / f"{name}.png")
        return self._img[name]

    def phantom(self, meta, raw_meas, rule):
        cals = {pid: dv.calibrate(raw_meas[raw_meas["patient_id"] != pid], self.base, verbose_notes=False)
                for pid in pc.BASE_PICK}
        ch = {pid: hashlib.md5(json.dumps(c, sort_keys=True, default=str).encode()).hexdigest() for pid, c in cals.items()}
        rows, n_sw = [], 0
        for m in meta:
            b = self.raw_b[self.raw_b.image_id == m["image_id"]].iloc[0]
            ct = self.cals_t[m["patient_id"]]
            base_h = 0.0 if m["patient_id"] != "01" else float(-ct["hirschberg_pd_per_mm"] * b.reg_tx_mm - ct["reflex_h0_pd"])
            axis = None if m["axis"] == "-" else m["axis"]
            if m["mode"] == "version":
                tr = pc.truth_of("h", 0, "", base_h)
            else:
                tr = pc.truth_of(axis or "h", m["dpd"], m["side"] if axis else "", base_h)
            js = load_json(pc.OUT_DIR / "labels" / f"{m['name']}.json")
            r = self.jm.get(f"phantom/{m['name']}")
            use = use_mask(features(js, r), r, rule)
            n_sw += sum(use)
            cal = cals[m["patient_id"]]
            key = (m["name"], use, ch[m["patient_id"]])
            if key not in self._ph_cache:
                rawm = {**dv.raw_measure(apply(js, r, use), self.image(m["name"]), cal), "age": m["age"]}
                o = dv.finalize(rawm, {**cal, **MIX})
                self._ph_cache[key] = (o.get("dev_h_type"), o.get("dev_h_pd"))
            ht, H = self._ph_cache[key]
            rows.append(dict(name=m["name"], mode=m["mode"], mag=abs(m["dpd"]), side=m["side"], axis=m["axis"],
                             use_od=use[0], use_os=use[1], hit=ht == tr["true_h_type"], H=H, true_h=tr["true_h"], h_type=ht))
        return pd.DataFrame(rows), n_sw


def summarize(df):
    f, b0 = df[df["mode"].isin(["fixed", "random"])], df[df["mode"] == "base"]
    v = df[df["mode"] == "version"]
    out = dict(total=(int(f.hit.sum()), len(f)), sens={int(k): (int(g.hit.sum()), len(g)) for k, g in f.groupby("mag")})
    if len(b0):
        out["spec"] = (int((b0.h_type == "ortho").sum()), len(b0))
    if len(v):
        out["version"] = (int((v.h_type == "ortho").sum()), len(v))
    return out


def mcnemar(a, b):
    """a=기존, b=규칙 (같은 순서의 hit 시리즈). 살림·잃음·양측 정확 p."""
    from scipy.stats import binomtest
    saved, lost = int((~a & b).sum()), int((a & ~b).sum())
    p = binomtest(saved, saved + lost, 0.5).pvalue if saved + lost else 1.0
    return saved, lost, float(p)


# ------------------------------------------------------------------ 설계
def design():
    t0 = time.time()
    B = Bench()
    meta = json.loads((WORK / "phantom_meta.json").read_text(encoding="utf-8"))      # 바탕 + 고정 모드 (설계 세트)
    assert {m["mode"] for m in meta} == {"base", "fixed"}
    rules = [NONE] + [(f, t) for f, ts in FAMILIES.items() for t in ts]
    rows = []
    for i, rule in enumerate(rules):
        raw, sw_real = B.real_raw(rule)
        df, sw_ph = B.phantom(meta, raw, rule)
        s = summarize(df)
        rows.append(dict(family=rule[0], t=rule[1], total=s["total"][0], n=s["total"][1],
                         **{f"h{k}": v[0] for k, v in s["sens"].items()}, spec=s["spec"][0],
                         sw_phantom=sw_ph, sw_real=sw_real))
        print(f"[{i + 1}/{len(rules)} {time.time() - t0:.0f}s] {rule}: 합계 {s['total'][0]}/{s['total'][1]}"
              f" {s['sens']} 특이도 {s['spec'][0]}/13 · 바꾼 눈 팬텀 {sw_ph} 실제 {sw_real}", flush=True)
    tab = pd.DataFrame(rows)
    tab.to_csv(WORK / "design_table.csv", index=False, encoding="utf-8-sig")
    base_total, base_spec = int(tab.iloc[0].total), int(tab.iloc[0].spec)
    cand = tab.iloc[1:]
    cand = cand[cand.spec >= max(10, 0)]
    cand = cand.assign(order=cand.family.map({"A": 0, "B": 1, "C": 2}))
    cand = cand.sort_values(["total", "sw_phantom", "order"], ascending=[False, True, True])
    best = cand.iloc[0] if len(cand) else None
    rule = dict(created=time.strftime("%Y-%m-%d %H:%M"), baseline_total=base_total, baseline_spec=base_spec,
                stop=bool(best is None or best.total <= base_total))
    if best is not None:
        rule.update(family=best.family, t=float(best.t), design_total=int(best.total), design_spec=int(best.spec),
                    sw_phantom=int(best.sw_phantom), sw_real=int(best.sw_real))
    (WORK / "rule.json").write_text(json.dumps(rule, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n설계 결과 (상위 8)\n", cand.head(8).drop(columns="order").to_string(index=False))
    print("\n고른 규칙:", json.dumps(rule, ensure_ascii=False))


# ------------------------------------------------------------------ 검증
def test():
    t0 = time.time()
    rule_js = json.loads((WORK / "rule.json").read_text(encoding="utf-8"))
    if rule_js.get("stop"):
        sys.exit("설계에서 기존을 넘는 후보가 없어 검증하지 않는다 (README 2차).")
    rule = (rule_js["family"], rule_js["t"])
    B = Bench()
    meta_d = json.loads((WORK / "phantom_meta.json").read_text(encoding="utf-8"))
    meta_t = json.loads((WORK / "phantom_meta2.json").read_text(encoding="utf-8"))
    raw_0, _ = B.real_raw(NONE)
    raw_r, sw_real = B.real_raw(rule)
    res = dict(rule=rule_js, real_switched_eyes=sw_real)
    res["real_base"], res["real_rule"] = real_eval(raw_0, B.base), real_eval(raw_r, B.base)
    print(f"실제 사진 {time.time() - t0:.0f}s", flush=True)
    tabs = {}
    for tag, meta in (("design", meta_d), ("test", meta_t)):
        d0, _ = B.phantom(meta, raw_0, NONE)
        d1, sw = B.phantom(meta, raw_r, rule)
        tabs[tag] = (d0, d1)
        res[f"{tag}_base"], res[f"{tag}_rule"] = summarize(d0), summarize(d1)
        res[f"{tag}_rule"]["switched_eyes"] = sw
        for mode in sorted(set(d0["mode"])):
            k = d0["mode"] == mode
            res[f"{tag}_mcnemar_{mode}"] = mcnemar(d0.hit[k].reset_index(drop=True), d1.hit[k].reset_index(drop=True))
        print(f"{tag} {time.time() - t0:.0f}s", flush=True)
    pd.concat([d.assign(path=p, set=t) for t, (a, b) in tabs.items() for p, d in (("base", a), ("rule", b))]).to_csv(
        WORK / "phantom_rows2.csv", index=False, encoding="utf-8-sig")

    tb, tr, rb, rr = res["test_base"], res["test_rule"], res["real_base"], res["real_rule"]
    crit = {
        "1 무작위 모드 유형 일치 합계 상승": tr["total"][0] > tb["total"][0],
        "2 특이도 유지 (바탕 13 ≥ 10, 시선 이동 ≥ 기존)": res["design_rule"]["spec"][0] >= 10 and tr["version"][0] >= tb["version"][0],
        "3 실제 16장 새 오류 없음": not (set(rr["wrong"]) - set(rb["wrong"])),
        "4 편위량 MAE 0.5Δ 넘게 악화 없음": rr["mae"] <= rb["mae"] + 0.5,
    }
    res["criteria"], res["adopt"] = crit, all(crit.values())
    (WORK / "result2.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")

    db, dr = res["design_base"], res["design_rule"]
    fam, t = rule
    cond = {"A": f"SAM–팀원 중심 수평 거리 > {t}mm", "B": f"코·귀쪽 호 보임 비율 < {t}", "C": f"SAM iris_fit_iou < {t}"}[fam]
    s_t, l_t, p_t = res["test_mcnemar_random"]
    L = ["# hybrid 2차 결과: 상황별 선택 규칙", "", f"생성 {time.strftime('%Y-%m-%d %H:%M')} · 기준은 README '2차' (설계 전에 정함)", "",
         f"**고른 규칙 (설계 세트에서):** {FAM_NAME[fam]} 계열 — 눈별로 {cond} 이면 그 눈의 홍채 중심만 팀원 값 (팀원 측정 ok 일 때)", "",
         "| 항목 | 기존 (SAM) | 선택 규칙 |", "|---|---|---|"]
    for mag in sorted(tb["sens"]):
        L.append(f"| **검증** 무작위 모드 {mag}Δ | {frac(tb['sens'][mag])} | {frac(tr['sens'][mag])} |")
    L += [f"| **검증** 무작위 모드 합계 | {frac(tb['total'])} | {frac(tr['total'])} |",
          f"| **검증** 시선 이동 '정상' 판정 | {frac(tb['version'])} | {frac(tr['version'])} |",
          f"| 실제 16장 사시 민감도 | {frac(rb['sens'])} | {frac(rr['sens'])} |",
          f"| 실제 16장 정상 특이도 | {frac(rb['spec'])} | {frac(rr['spec'])} |",
          f"| 실제 16장 틀린 사진 | {', '.join(rb['wrong']) or '없음'} | {', '.join(rr['wrong']) or '없음'} |",
          f"| 편위량 MAE / RMSE | {rb['mae']:.2f} / {rb['rmse']:.2f}Δ ({rb['n_known']}장) | {rr['mae']:.2f} / {rr['rmse']:.2f}Δ ({rr['n_known']}장) |",
          f"| 반사 정합 성공 | {rb['reflex_ok'][0]}/{rb['reflex_ok'][1]} | {rr['reflex_ok'][0]}/{rr['reflex_ok'][1]} |",
          f"| (참고, 설계 세트) 고정 모드 합계 | {frac(db['total'])} | {frac(dr['total'])} |",
          f"| (참고, 설계 세트) 바탕 특이도 | {frac(db['spec'])} | {frac(dr['spec'])} |", "",
          f"- 검증 무작위 모드: 살림 {s_t} · 잃음 {l_t} (McNemar 정확 검정 양측 p = {p_t:.2f})",
          f"- 바꾼 눈: 검증 팬텀 {tr['switched_eyes']}, 설계 팬텀 {dr['switched_eyes']}, 실제 사진 {sw_real} (눈 106개 중)", "",
          "## 채택 기준", ""]
    L += [f"- {'✅' if v else '❌'} {k}" for k, v in crit.items()]
    L += ["", f"**판정: {'채택 검토' if res['adopt'] else '채택하지 않음'}**", "",
          "## 설계 표 (29개 후보, 고정 모드 156건 + 바탕 13장)", "",
          "| 계열 | 문턱 | 합계 | 12Δ | 20Δ | 30Δ | 바탕 특이도 | 바꾼 눈(팬텀) | 바꾼 눈(실제) |", "|---|---|---|---|---|---|---|---|---|"]
    for r in pd.read_csv(WORK / "design_table.csv").itertuples():
        nm = "기존" if r.family == "base" else f"{r.family} {FAM_NAME[r.family]}"
        L.append(f"| {nm} | {'' if pd.isna(r.t) else r.t} | {r.total}/{r.n} | {r.h12} | {r.h20} | {r.h30} | {r.spec}/13 | {r.sw_phantom} | {r.sw_real} |")
    (HERE / "결과2.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--design", action="store_true")
    g.add_argument("--test", action="store_true")
    a = ap.parse_args()
    design() if a.design else test()
