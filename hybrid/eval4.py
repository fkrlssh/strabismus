"""비교 자료(PDF) 4방식용: 실제 사진을 모두 '자동 경로'(검수 라벨 없이 자동 표시만)로 같은 코드에서 판정.

기존 = SAM 자동 라벨 (3차 C0) · 병합1 = SAM 자동 + 종민 홍채 전부 교체 · 병합2 = SAM 자동 + 규칙 A(0.8mm)
· 세영 = periseg 환자 제외 fold 모델 (3차 C1). 보정값은 3차와 같이 아이 단위 교차검증(LOPO).
채택 판정용이 아니라 설명용 숫자다 (3차 사전 기준은 eval3.py · 결과3.md).

입력: work/labels_sam_auto, work/labels_ps (sylee_label.py), work/jm_iris4.json (tf_iris.py tasks4.json jm_iris4.json)
→ work/auto4_metrics.json

    python hybrid/eval4.py
"""
from __future__ import annotations

import json
import sys
import time

sys.stdout.reconfigure(encoding="utf-8")
from eval3 import WORK, RULE, Real, load_json  # noqa: E402
import select_rule as sr  # noqa: E402
from evaluate import replace_iris  # noqa: E402


def main():
    t0 = time.time()
    real = Real()
    jm = json.loads((WORK / "jm_iris4.json").read_text(encoding="utf-8"))
    sam = {p.stem: load_json(p) for p in (WORK / "labels_sam_auto").glob("*.json")}
    ps = {p.stem: load_json(p) for p in (WORK / "labels_ps").glob("*.json")}
    assert len(sam) == len(ps) == len(jm) == 53, (len(sam), len(ps), len(jm))

    def merge1(iid):
        js, ok = replace_iris(sam[iid], jm[f"real/sam/{iid}"])
        return js, 2 * ok

    def merge2(iid):
        r = jm[f"real/sam/{iid}"]
        use = sr.use_mask(sr.features(sam[iid], r), r, RULE)
        return sr.apply(sam[iid], r, use), sum(use)

    build = {"기존": lambda i: (sam[i], 0), "병합1": merge1, "병합2": merge2, "세영": lambda i: (ps[i], 0)}
    out = {}
    for k, fn in build.items():
        made = {i: fn(i) for i in sam}
        r = real.evaluate(real.raw({i: v[0] for i, v in made.items()}))
        r["sw_real"] = int(sum(v[1] for v in made.values()))
        out[k] = r
        print(f"[{time.time() - t0:.0f}s] {k}: 유형 {r['type']} 정상 {r['spec']} 틀림 {r['wrong']} 실패 {r['fail']}"
              f" MAE {r['mae']:.2f} ({r['n_known']}/{r['n_known_all']}) ±10Δ {r['w10']} 바꾼 눈 {r['sw_real']}", flush=True)
    (WORK / "auto4_metrics.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print("저장 work/auto4_metrics.json")


if __name__ == "__main__":
    main()
