"""모호한 반사 정합의 다중 가설 시험 (채택 안 함). multi_hypothesis.patch 를 scripts/deviation.py 에 적용한 뒤 실행한다.
패치 없이 돌리면 두 조건이 같은 결과를 낸다(플래그를 읽는 코드가 없음)."""
import sys, json, math, numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
import deviation as dv
TRUTH = {"02": "eso", "11": "exo", "12": "exo", "03": "ortho", "09": "ortho", "10": "ortho"}
base0 = json.loads(json.dumps(dv.DEFAULT_CAL))
raw = dv.raw_all(base0)
print("reg_alt:", raw.loc[raw.reg_alt.notna(), ["image_id", "reg_alt"]].to_string())
for flag in (False, True):
    base = {**base0, "reflex_multi_hypothesis": flag}
    ns = dv.evaluate_new_subject(raw, base)
    t = ns[(ns.in_scope == 1) & (ns.dev_ok == 1) & ns.patient_id.isin(TRUTH)]
    hit = t.dev_h_type == t.patient_id.map(TRUTH)
    sc = ns[ns.in_scope == 1]
    print(f"\n=== multi={flag}: 판정 {int(hit.sum())}/{len(t)} 틀린: {list(t[~hit].image_id)}")
    print("신뢰도(대상 36, 새 사람):", sc.dev_h_conf.value_counts().to_dict(), " 전체 53:", ns.dev_h_conf.value_counts().to_dict())
    ch = ns[ns.image_id.isin(raw.loc[raw.reg_alt.notna(), "image_id"])]
    print(ch[["image_id", "dev_h_canthal_corr_pd", "dev_h_asym_pd", "dev_h_reflex_cands", "dev_h_pd", "dev_h_sigma_pd", "dev_h_conf", "dev_h_type"]].to_string())
    print("환자별 H 중앙값:", t.groupby("patient_id").dev_h_pd.median().round(1).to_dict())
