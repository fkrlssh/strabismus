"""2차 진단 (규칙을 다시 고르지 않음): 규칙이 팀원 값으로 바꾼 눈에서 실제로 팀원 중심이 더 가까웠나.
정답 중심 = 바탕 라벨 + 합성 이동량 (무작위 모드는 gen_physics 상수, 시선 이동은 두 눈 모두).
→ work/switch_diag.csv
"""
from __future__ import annotations

import json
import sys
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

WORK = HERE / "work"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    rule = json.loads((WORK / "rule.json").read_text(encoding="utf-8"))
    rule = (rule["family"], rule["t"])
    jm = {**json.loads((WORK / "jm_iris.json").read_text(encoding="utf-8")),
          **json.loads((WORK / "jm_iris2.json").read_text(encoding="utf-8"))}
    base = json.loads(json.dumps(dv.DEFAULT_CAL))
    raw = dv.raw_all(base)
    cals = {pid: dv.calibrate(raw[raw["patient_id"] != pid], base, verbose_notes=False) for pid in pc.BASE_PICK}
    meta = [dict(m, set="design") for m in json.loads((WORK / "phantom_meta.json").read_text(encoding="utf-8"))] + \
           [dict(m, set="test") for m in json.loads((WORK / "phantom_meta2.json").read_text(encoding="utf-8"))]
    hits = pd.read_csv(WORK / "phantom_rows2.csv")
    hits = hits.set_index(["set", "path", "name"])["hit"]
    rows, img_cache = [], {}
    for m in meta:
        js0 = load_json(LABELME_DIR / f"{m['image_id']}.json")
        if m["image_id"] not in img_cache:
            img_cache[m["image_id"]] = imread(IMG_DIR / f"{m['image_id']}.jpg")
        img, cal = img_cache[m["image_id"]], cals[m["patient_id"]]
        shift = {s: np.zeros(2) for s in SIDES}
        if m["mode"] in ("fixed", "random"):
            L = pc.gen_physics(m["name"])[:2] if m["mode"] == "random" else (None, None)
            shift[m["side"]] = pc.synth_rotation(img, js0, m["side"], "h", m["dpd"], cal, *L)[1]
        elif m["mode"] == "version":
            sgn = {"OD": 1, "OS": -1} if m["axis"] == "h" else {"OD": 1, "OS": 1}
            for s in SIDES:
                shift[s] = pc.synth_rotation(img, js0, s, m["axis"], sgn[s] * m["dpd"], cal)[1]
        E0 = parse_labelme(js0)["eyes"]
        R, ppm = dv.face_frame(E0), dv.binocular_scale(E0)
        js = load_json(pc.OUT_DIR / "labels" / f"{m['name']}.json")
        r = jm.get(f"phantom/{m['name']}")
        use = sr.use_mask(sr.features(js, r), r, rule)
        Ef = parse_labelme(js)["eyes"]
        for i, s in enumerate(SIDES):
            if not use[i]:
                continue
            c_true = np.asarray(E0[s]["iris"][0], float) + shift[s]
            e_sam = float(abs(R[0] @ (np.asarray(Ef[s]["iris"][0], float) - c_true)) / ppm)
            e_jm = float(abs(R[0] @ (np.asarray(r[s][:2], float) - c_true)) / ppm)
            rows.append(dict(set=m["set"], mode=m["mode"], name=m["name"], eye=s, rotated=(s == m["side"]) or m["mode"] == "version",
                             e_sam=e_sam, e_jm=e_jm, jm_conf=r.get("confidence"),
                             hit_base=bool(hits.get((m["set"], "base", m["name"]))), hit_rule=bool(hits.get((m["set"], "rule", m["name"])))))
    d = pd.DataFrame(rows)
    d.to_csv(WORK / "switch_diag.csv", index=False, encoding="utf-8-sig")
    print(f"규칙 {rule}: 바꾼 눈의 수평 중심 오차 (mm, 중앙값) — 1mm ≈ 9Δ")
    for (st, mode), g in d.groupby(["set", "mode"]):
        better = (g.e_jm < g.e_sam).mean()
        print(f"  {st:6s} {mode:8s} n={len(g):3d}: SAM {g.e_sam.median():.2f} / 팀원 {g.e_jm.median():.2f} | 팀원이 더 가까움 {better:.0%}"
              f" | 팀원 오차 > 0.5mm {int((g.e_jm > .5).sum())} | SAM 오차 > 0.5mm {int((g.e_sam > .5).sum())}"
              f" | 판정 살림 {int((~g.hit_base & g.hit_rule).sum())} 잃음 {int((g.hit_base & ~g.hit_rule).sum())} (사진 중복 가능)")
    for st, g in d.groupby("set"):
        print(f"  {st} 팀원 신뢰도 분포", g.jm_conf.value_counts().to_dict())


if __name__ == "__main__":
    main()
