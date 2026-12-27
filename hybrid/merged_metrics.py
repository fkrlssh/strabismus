"""병합 지표 한 표: 기존(SAM) / 병합 1 (팀원 홍채 전부 교체, 1차) / 병합 2 (상황별 선택 규칙, 2차).
같은 코드(select_rule.Bench)로 설계 세트·검증 세트·실제 사진을 모두 잰다. 규칙을 고르지 않는다(보고만).
→ work/merged_metrics.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))
sys.path.insert(0, str(HERE))
import select_rule as sr  # noqa: E402
from evaluate import real_eval, replace_iris  # noqa: E402

WORK = HERE / "work"
_use, _apply = sr.use_mask, sr.apply


def run(rule, full_swap=False):
    """full_swap: 1차와 같이 팀원 측정 ok 이면 두 눈의 중심·반지름을 모두 바꾼다."""
    if full_swap:
        sr.use_mask = lambda feat, r, rl: (True, True) if sr._ok(r) else (False, False)
        sr.apply = lambda js, r, use: replace_iris(js, r)[0] if any(use) else js
    try:
        B = sr.Bench()
        raw, sw_real = B.real_raw(rule)
        out = dict(real=real_eval(raw, B.base), sw_real=sw_real)
        for tag, f in (("design", "phantom_meta.json"), ("test", "phantom_meta2.json")):
            df, sw = B.phantom(json.loads((WORK / f).read_text(encoding="utf-8")), raw, rule)
            out[tag] = sr.summarize(df)
            out[tag]["switched_eyes"] = sw
            out[f"{tag}_hits"] = df.set_index("name")["hit"].to_dict()
        return out
    finally:
        sr.use_mask, sr.apply = _use, _apply


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    rule = json.loads((WORK / "rule.json").read_text(encoding="utf-8"))
    res = {"기존": run(sr.NONE), "병합1_전부교체": run(("ALL", None), full_swap=True),
           "병합2_선택규칙": run((rule["family"], rule["t"]))}
    (WORK / "merged_metrics.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    for k, v in res.items():
        d, t, r = v["design"], v["test"], v["real"]
        print(f"{k}: 고정 {d['total']} {d['sens']} 바탕 {d['spec']} | 무작위 {t['total']} {t['sens']} 시선이동 {t['version']}"
              f" | 실제 민감 {r['sens']} 특이 {r['spec']} 틀림 {r['wrong']} MAE {r['mae']:.2f} ({r['n_known']}) ±10 {r['w10']}"
              f" 반사 {r['reflex_ok']} | 바꾼 눈 실제 {v['sw_real']} 팬텀 {d['switched_eyes']}+{t['switched_eyes']}")


if __name__ == "__main__":
    main()
