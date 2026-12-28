"""3차 3단계 (strabismus 환경): C0–C3 를 실제 자동 경로·팬텀 설계·팬텀 검증에서 같은 코드로 평가 (README '3차').

입력: work/labels_sam_auto, work/labels_ps, work/labels_ps_ph (sylee_label.py), work/jm_iris3.json (tf_iris.py),
      outputs/phantom_check/labels (SAM 팬텀 라벨, 2차와 같음), work/phantom_meta*.json
→ work/result3.json, work/phantom_rows3.csv, 결과3.md

    python hybrid/eval3.py           # 전체
    python hybrid/eval3.py --check   # 점검만: C0 팬텀 = 2차 기존 값, 검수 라벨 → 실제 16/16 · MAE 4.38
"""
from __future__ import annotations

import argparse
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
sys.path.insert(0, str(HERE))
from common import IMG_DIR, LABELME_DIR, SIDES, imread, load_json, parse_labelme  # noqa: E402
import deviation as dv  # noqa: E402
import phantom_check as pc  # noqa: E402
import select_rule as sr  # noqa: E402
from evaluate import MIX, frac  # noqa: E402
from validation_report import TRUTH  # noqa: E402

WORK = HERE / "work"
RULE = ("A", 0.8)
CANDS = ["C0", "C1", "C2", "C3"]
NAMES = {"C0": "SAM 자동 (지금 데모)", "C1": "periseg (sylee 채택)", "C2": "periseg + jongmin 골라 쓰기",
         "C3": "세 홍채 중심 가운뎃값"}
K = 9.3   # Δ/mm (limbal)


# ------------------------------------------------------------------ 후보 라벨
def centres(js):
    E = parse_labelme(js)["eyes"]
    return {s: (None if E[s]["iris"] is None else np.asarray(E[s]["iris"][0], float)) for s in SIDES}


def set_centres(js, cs):
    j = copy.deepcopy(js)
    for sh in j.get("shapes", []):
        part, _, side = sh["label"].rpartition("_")
        if part == "iris" and side in SIDES and cs.get(side) is not None:
            (x0, y0), (x1, y1) = sh["points"][:2]
            rad = math.hypot(x1 - x0, y1 - y0)
            cx, cy = map(float, cs[side])
            sh["points"], sh["shape_type"] = [[cx, cy], [cx + rad, cy]], "circle"
    return j


def build(cand, sam_js, ps_js, r):
    if cand == "C0":
        return sam_js
    if cand == "C1":
        return ps_js
    if cand == "C2":
        return sr.apply(ps_js, r, sr.use_mask(sr.features(ps_js, r), r, RULE))
    cs_s, cs_p = centres(sam_js), centres(ps_js)          # C3
    out = {}
    for s in SIDES:
        pts = [c for c in (cs_s[s], cs_p[s]) if c is not None]
        if sr._ok(r):
            pts.append(np.asarray(r[s][:2], float))
        out[s] = None if cs_p[s] is None or not pts else (np.median(pts, 0) if len(pts) == 3 else np.mean(pts, 0))
    return set_centres(ps_js, out)


# ------------------------------------------------------------------ 실제 자동 경로
class Real:
    def __init__(self):
        self.base = json.loads(json.dumps(dv.DEFAULT_CAL))
        self.raw_b = dv.raw_all(self.base)
        rk = set(dv.raw_measure(load_json(next(LABELME_DIR.glob("*.json"))), None, self.base))
        rk |= {c for c in self.raw_b.columns if c.startswith("reg_")}
        self.meta_cols = [c for c in self.raw_b.columns if c not in rk]
        pids = sorted(self.raw_b.loc[dv.in_scope(self.raw_b), "patient_id"].unique())
        self.cal_new = {p: dv.calibrate(self.raw_b[self.raw_b.patient_id != p], self.base, verbose_notes=False) for p in pids}
        ok = self.raw_b[(self.raw_b.dev_ok == 1) & dv.in_scope(self.raw_b)]
        self.ok_b = ok
        self.cal_known = {p: dv.calibrate(ok[ok.patient_id != p], self.base, verbose_notes=False) for p in ok.patient_id.unique()}
        self._img = {}

    def image(self, iid):
        if iid not in self._img:
            self._img[iid] = imread(IMG_DIR / f"{iid}.jpg")
        return self._img[iid]

    def raw(self, labels: dict):
        """labels: image_id → LabelMe dict. 검수 라벨의 메타 열 + 자동 라벨 측정값."""
        rows = []
        for row in self.raw_b.to_dict("records"):
            m = {c: row[c] for c in self.meta_cols}
            rows.append({**m, **dv.raw_measure(labels[row["image_id"]], self.image(row["image_id"]), self.base)})
        return pd.DataFrame(rows).reindex(columns=self.raw_b.columns)

    def evaluate(self, raw):
        """16장 판정(측정 실패 = 오류) + 정렬 상태를 아는 사진의 편위량 오차(진값 = 검수 라벨 반사, 추정 = 이 라벨의 기하)."""
        res = {}
        t = raw[dv.in_scope(raw) & raw.patient_id.isin(TRUTH)]
        rows = []
        for p, g in t.groupby("patient_id"):
            f = dv.finalize_all(g, self.cal_new[p], use_bias=False)
            for (_, a), (_, o) in zip(g.iterrows(), f.iterrows()):
                rows.append(dict(image_id=a.image_id, truth=TRUTH[p], ok=bool(a.dev_ok == 1),
                                 h_type=o.get("dev_h_type") if a.dev_ok == 1 else "fail", H=o.get("dev_h_pd")))
        j = pd.DataFrame(rows)
        st, nm = j[j.truth != "ortho"], j[j.truth == "ortho"]
        res.update(sens=(int((st.h_type.isin(["eso", "exo"])).sum()), len(st)), type=(int((st.h_type == st.truth).sum()), len(st)),
                   spec=(int((nm.h_type == "ortho").sum()), len(nm)), wrong=sorted(j.loc[j.h_type != j.truth, "image_id"]),
                   fail=sorted(j.loc[~j.ok, "image_id"]), H={r.image_id: (None if pd.isna(r.H) else round(float(r.H), 1)) for r in j.itertuples()},
                   types={r.image_id: r.h_type for r in j.itertuples()})
        err = {}
        auto = raw.set_index("image_id")
        for r in self.ok_b.itertuples():
            c = self.cal_known[r.patient_id]
            if r.reg_ok:
                truth = -c["hirschberg_pd_per_mm"] * r.reg_tx_mm - c["reflex_h0_pd"]
            elif r.gt_photo_state in dv.REF_STATES:
                truth = 0.0
            else:
                continue
            a = auto.loc[r.image_id]
            if a.dev_ok != 1:
                err[r.image_id] = None
                continue
            o = dv.finalize({**dv._clean(a.to_dict()), "image_id": r.image_id, "reg_ok": 0}, c, None)
            err[r.image_id] = float(o["dev_h_pd"] - truth)
        e = pd.Series({k: v for k, v in err.items() if v is not None}, dtype=float)
        res.update(err=err, mae=float(e.abs().mean()), rmse=float(np.sqrt((e ** 2).mean())), w10=int((e.abs() <= 10).sum()),
                   n_known=len(e), n_known_all=len(err), reflex_ok=(int(raw.reg_ok.sum()), len(raw)), dev_ok=(int(raw.dev_ok.sum()), len(raw)))
        return res


def label_error(labels: dict):
    """검수 라벨 대비 홍채 중심(mm)·판정 수평 성분(Δ) 오차, 53장 106눈."""
    out = []
    for jp in sorted(LABELME_DIR.glob("*.json")):
        Rf = parse_labelme(load_json(jp))["eyes"]
        G = parse_labelme(labels[jp.stem])["eyes"]
        if any(Rf[s]["iris"] is None or Rf[s]["eye"] is None for s in SIDES):
            continue
        ppm, R = dv.binocular_scale(Rf), dv.face_frame(Rf)
        for s in SIDES:
            if G[s]["iris"] is None or G[s]["eye"] is None:
                out.append(dict(iris=np.nan, h=np.nan))
                continue
            rc, gc = np.asarray(Rf[s]["iris"][0], float), np.asarray(G[s]["iris"][0], float)
            rm, gm = (np.asarray(dv._canthi(E[s], s)[0], float) for E in (Rf, G))
            out.append(dict(iris=float(np.linalg.norm(gc - rc) / ppm), h=float(abs(R[0] @ ((gc - gm) - (rc - rm))) / ppm * K)))
    d = pd.DataFrame(out)
    return dict(iris_med=float(d.iris.median()), iris_p90=float(d.iris.quantile(.9)), iris_gt1=int((d.iris > 1).sum()),
                h_med=float(d.h.median()), h_p90=float(d.h.quantile(.9)), missing=int(d.iris.isna().sum()), eyes=len(d))


# ------------------------------------------------------------------ 팬텀
def phantom(real: Real, meta, cand, sam_lab, ps_lab, jm):
    cals = {pid: dv.calibrate(real.raw_b[real.raw_b.patient_id != pid], real.base, verbose_notes=False) for pid in pc.BASE_PICK}
    rows, img = [], {}
    for m in meta:
        b = real.raw_b[real.raw_b.image_id == m["image_id"]].iloc[0]
        ct = cals[m["patient_id"]]
        base_h = 0.0 if m["patient_id"] != "01" else float(-ct["hirschberg_pd_per_mm"] * b.reg_tx_mm - ct["reflex_h0_pd"])
        axis = None if m["axis"] == "-" else m["axis"]
        tr = pc.truth_of("h", 0, "", base_h) if m["mode"] == "version" else pc.truth_of(axis or "h", m["dpd"], m["side"] if axis else "", base_h)
        sam_js = sam_lab(m["name"])
        js = sam_js if cand == "C0" else build(cand, sam_js, ps_lab(m["name"]), jm.get(f"phantom/ps/{m['name']}"))
        sim = imread(WORK / "phantom" / f"{m['name']}.png")
        o = dv.finalize({**dv.raw_measure(js, sim, ct), "age": m["age"]}, {**ct, **MIX})
        rows.append(dict(name=m["name"], mode=m["mode"], mag=abs(m["dpd"]), hit=o.get("dev_h_type") == tr["true_h_type"],
                         h_type=o.get("dev_h_type"), H=o.get("dev_h_pd"), true_h=tr["true_h"], cand=cand))
    return pd.DataFrame(rows)


def check():
    real = Real()
    rv = real.evaluate(real.raw({jp.stem: load_json(jp) for jp in LABELME_DIR.glob("*.json")}))
    print(f"검수 라벨 → 실제 민감 {rv['sens']} 유형 {rv['type']} 특이 {rv['spec']} 틀림 {rv['wrong']} MAE {rv['mae']:.2f} ({rv['n_known']}장)")
    meta = (json.loads((WORK / "phantom_meta.json").read_text(encoding="utf-8"))
            + json.loads((WORK / "phantom_meta2.json").read_text(encoding="utf-8")))
    df = phantom(real, meta, "C0", lambda n: load_json(pc.OUT_DIR / "labels" / f"{n}.json"), None, {})
    s = sr.summarize(df[df["mode"].isin(["fixed", "base"])]), sr.summarize(df[df["mode"].isin(["random", "version"])])
    print(f"C0 팬텀 설계 {s[0]['total']} 바탕 {s[0]['spec']} | 검증 {s[1]['total']} 시선 이동 {s[1]['version']}")
    return rv, s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if args.check:
        check()
        return
    t0 = time.time()
    real = Real()
    jm = json.loads((WORK / "jm_iris3.json").read_text(encoding="utf-8"))
    sam_real = {p.stem: load_json(p) for p in (WORK / "labels_sam_auto").glob("*.json")}
    ps_real = {p.stem: load_json(p) for p in (WORK / "labels_ps").glob("*.json")}
    assert len(sam_real) == len(ps_real) == 53, (len(sam_real), len(ps_real))
    meta = (json.loads((WORK / "phantom_meta.json").read_text(encoding="utf-8"))
            + json.loads((WORK / "phantom_meta2.json").read_text(encoding="utf-8")))
    sam_lab = lambda n: load_json(pc.OUT_DIR / "labels" / f"{n}.json")  # noqa: E731
    ps_lab = lambda n: load_json(WORK / "labels_ps_ph" / f"{n}.json")  # noqa: E731

    res, tabs = {}, []
    for c in CANDS:
        labels = {iid: build(c, sam_real[iid], ps_real[iid], jm.get(f"real/ps/{iid}")) for iid in sam_real}
        r = dict(real=real.evaluate(real.raw(labels)), label_err=label_error(labels))
        df = phantom(real, meta, c, sam_lab, ps_lab, jm)
        tabs.append(df)
        r["design"] = sr.summarize(df[df["mode"].isin(["fixed", "base"])])
        r["test"] = sr.summarize(df[df["mode"].isin(["random", "version"])])
        r["hits"] = df.set_index("name").hit.to_dict()
        res[c] = r
        print(f"[{time.time() - t0:.0f}s] {c}: 실제 {r['real']['sens']} {r['real']['spec']} 틀림 {r['real']['wrong']} MAE {r['real']['mae']:.2f}"
              f"({r['real']['n_known']}) | 설계 {r['design']['total']} 바탕 {r['design']['spec']} | 검증 {r['test']['total']}"
              f" 시선 {r['test']['version']} | 라벨 홍채 p90 {r['label_err']['iris_p90']:.2f}mm 수평 p90 {r['label_err']['h_p90']:.1f}Δ", flush=True)
    pd.concat(tabs).to_csv(WORK / "phantom_rows3.csv", index=False, encoding="utf-8-sig")

    b = res["C0"]
    hb = pd.Series(b["hits"])
    for c in CANDS[1:]:
        r = res[c]
        common = [k for k, v in b["real"]["err"].items() if v is not None and r["real"]["err"].get(k) is not None]
        mae_c = lambda rr: float(np.mean([abs(rr["real"]["err"][k]) for k in common])) if common else float("nan")  # noqa: E731
        hc = pd.Series(r["hits"])
        r["mcnemar"] = {tag: sr.mcnemar(hb[hb.index.str.contains(tag)], hc[hc.index.str.contains(tag)])
                        for tag in ("_rnd_", "_ver_", "_OD_h|_OS_h")}
        r["mae_common"] = (mae_c(b), mae_c(r), len(common))
        r["criteria"] = {
            "1 실제 16장 새 오류 없음": set(r["real"]["wrong"]) <= set(b["real"]["wrong"]),
            "2 편위량 MAE 0.5Δ 넘게 악화 없음 (공통 사진)": mae_c(r) <= mae_c(b) + 0.5,
            "3 팬텀 검증 무작위 C0 이상": r["test"]["total"][0] >= b["test"]["total"][0],
            "4 팬텀 시선 이동 '정상' C0 이상": r["test"]["version"][0] >= b["test"]["version"][0],
            "5 팬텀 바탕 특이도 C0 이상": r["design"]["spec"][0] >= b["design"]["spec"][0],
        }
        r["pass"] = all(r["criteria"].values())
    passed = [c for c in CANDS[1:] if res[c]["pass"]]
    pick = max(passed, key=lambda c: (res[c]["test"]["total"][0], -CANDS.index(c))) if passed else None
    out = {c: {k: v for k, v in r.items() if k != "hits"} for c, r in res.items()}
    out["pick"] = pick
    (WORK / "result3.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    write_md(res, pick)


def write_md(res, pick):
    def f2(x):
        return frac(x) if isinstance(x, (list, tuple)) else str(x)
    L = ["# hybrid 3차 결과: sylee 눈 분할 모델(periseg) 결합", "",
         f"생성 {time.strftime('%Y-%m-%d %H:%M')} · 기준은 README '3차' (결과 보기 전에 정함) · periseg = 환자를 뺀 fold 모델, 시드 3개", "",
         "| 항목 | " + " | ".join(f"{c} {NAMES[c]}" for c in CANDS) + " |", "|---|" + "---|" * len(CANDS)]

    def row(label, fn):
        L.append(f"| {label} | " + " | ".join(fn(res[c]) for c in CANDS) + " |")
    row("실제 자동 경로 사시 → 내·외 맞음", lambda r: f2(r["real"]["type"]))
    row("실제 자동 경로 정상 → 정상", lambda r: f2(r["real"]["spec"]))
    row("실제 틀린 사진 (측정 실패 포함)", lambda r: ", ".join(r["real"]["wrong"]) or "없음")
    row("편위량 MAE / RMSE (잰 사진)", lambda r: f"{r['real']['mae']:.2f} / {r['real']['rmse']:.2f}Δ ({r['real']['n_known']}/{r['real']['n_known_all']})")
    row("편위량 ±10Δ 안", lambda r: f"{r['real']['w10']}/{r['real']['n_known']}")
    row("라벨 홍채 중심 오차 중앙값 / 상위10% / 1mm 초과", lambda r: f"{r['label_err']['iris_med']:.2f} / {r['label_err']['iris_p90']:.2f}mm / {r['label_err']['iris_gt1']}")
    row("라벨 수평 성분 오차 중앙값 / 상위10%", lambda r: f"{r['label_err']['h_med']:.1f} / {r['label_err']['h_p90']:.1f}Δ")
    row("팬텀 설계 고정 156", lambda r: f2(r["design"]["total"]))
    row("팬텀 설계 12/20/30Δ", lambda r: "/".join(str(r["design"]["sens"][k][0]) for k in sorted(r["design"]["sens"])))
    row("팬텀 바탕 특이도 13", lambda r: f2(r["design"]["spec"]))
    row("**팬텀 검증 무작위 156**", lambda r: f2(r["test"]["total"]))
    row("팬텀 검증 12/20/30Δ", lambda r: "/".join(str(r["test"]["sens"][k][0]) for k in sorted(r["test"]["sens"])))
    row("팬텀 시선 이동 '정상' 52", lambda r: f2(r["test"]["version"]))
    row("C0 대비 무작위 살림/잃음 (p)", lambda r: "-" if "mcnemar" not in r else "{} / {} (p {:.2f})".format(*r["mcnemar"]["_rnd_"]))
    row("C0 대비 시선 이동 살림/잃음 (p)", lambda r: "-" if "mcnemar" not in r else "{} / {} (p {:.2f})".format(*r["mcnemar"]["_ver_"]))
    L += ["", "## 채택 기준 (C0 대비)", ""]
    for c in CANDS[1:]:
        r = res[c]
        mb, mc, n = r["mae_common"]
        L.append(f"- **{c} {NAMES[c]}**: " + " · ".join(f"{'✅' if v else '❌'} {k}" for k, v in r["criteria"].items())
                 + f" (공통 {n}장 MAE {mb:.2f} → {mc:.2f}Δ)")
    L += ["", f"**판정: {pick + ' ' + NAMES[pick] + ' 채택 검토' if pick else '채택하지 않음'}**", "",
          "⚠ periseg 는 팬텀과 같은 합성기 핵심으로 만든 합성 눈으로 학습했다 → C1–C3 의 팬텀 점수는 상한이다."]
    (HERE / "결과3.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
