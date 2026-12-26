"""임상 기록(dataset/사시사위_고객30명_사진전체_261214.pdf 전사본) 로드 + 사진 시점 정답값.

data/clinical/clinical_records.csv       고객 1행 (30명, 이름 제외). patient_id = dataset 폴더 번호(사진 있는 12명만)
data/clinical/clinical_measurements.csv  사진 있는 12명의 검사값 long format (날짜가 적힌 값은 date 칸)

부호 규칙 (전 프로젝트 공통)
  수평 Δ : 외편위(exo, BI) +, 내편위(eso, BO) −
  수직    : v_dir = R_hyper / L_hyper (우안/좌안이 위), BU/BD = PDF 에 눈 없이 적힌 프리즘 기저 방향 원문
"""
from __future__ import annotations

import math
import sys
from datetime import date
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CLINICAL_DIR  # noqa: E402

# 사진 시점에 편위가 보일 것으로 기대되는가 (사진 1장으로 잡을 수 있는 것은 '현성' 편위뿐)
PHOTO_STATE_KO = {
    "manifest": "항상 보임(현성 사시)",
    "intermittent": "간헐적으로 보임(간헐성)",
    "latent": "보통 안 보임(잠복 사위, 융합 유지)",
    "resolved": "사진 시점 정위(회복)",
    "unknown": "불명",
    "no_photo": "사진 없음",
}
DATE_WINDOW_DAYS = 45   # 날짜 있는 검사값을 사진에 붙이는 최대 간격


def _num(v):
    try:
        f = float(v)
        return None if math.isnan(f) else f
    except (TypeError, ValueError):
        return None


def _to_date(s) -> date | None:
    if not isinstance(s, str) or not s.strip():
        return None
    p = [int(x) for x in s.strip().split("-")]
    return date(p[0], p[1], p[2] if len(p) > 2 else 15)     # 월 단위 기록은 15일로 간주


def load_records() -> pd.DataFrame:
    return pd.read_csv(CLINICAL_DIR / "clinical_records.csv", encoding="utf-8-sig", dtype={"patient_id": str})


def load_measurements() -> pd.DataFrame:
    return pd.read_csv(CLINICAL_DIR / "clinical_measurements.csv", encoding="utf-8-sig", dtype={"patient_id": str})


class ClinicalDB:
    def __init__(self):
        p = CLINICAL_DIR / "clinical_records.csv"
        self.ok = p.exists()
        if not self.ok:
            self.rec, self.meas = pd.DataFrame(), pd.DataFrame()
            return
        self.rec = load_records()
        self.meas = load_measurements()

    def record(self, patient_id: str) -> dict | None:
        if not self.ok:
            return None
        r = self.rec[self.rec["patient_id"] == patient_id]
        return None if r.empty else r.iloc[0].to_dict()

    def photo_reference(self, patient_id: str, photo_date: str) -> dict:
        """사진 1장에 붙일 임상 정답값. 값이 없으면 빈 칸(None)."""
        r = self.record(patient_id)
        out = dict(pdf_no=None, gt_pdf_type="", gt_h_dir="", gt_h_eye="", gt_h_state="", gt_h_pd=None,
                   gt_h_basis="", gt_v_dir="", gt_v_pd=None, gt_v_note="", gt_photo_state="")
        if r is None:
            return out
        out.update(pdf_no=int(r["pdf_no"]), gt_pdf_type=r["pdf_type"], gt_h_eye=r.get("h_eye") or "",
                   gt_h_state=r.get("h_state") or "", gt_photo_state=r.get("photo_state") or "")
        for k in ("gt_h_eye", "gt_h_state", "gt_photo_state"):
            if not isinstance(out[k], str):
                out[k] = ""
        pd_ = _num(r.get("h_ref_pd"))
        basis = f"환자 최대 편위(PDF: {r.get('h_max_text')})" if pd_ is not None else ""
        # 날짜가 적힌 수평 검사값이 사진 날짜 근처에 있으면 그 값을 쓴다
        d0 = _to_date(photo_date)
        m = self.meas[(self.meas["patient_id"] == patient_id) & (self.meas["axis"] == "H")
                      & (self.meas["use_for_photo"] == 1)]
        best = None
        for _, row in m.iterrows():
            d = _to_date(row["date"])
            s = _num(row["signed_pd"])
            if d is None or s is None or d0 is None:
                continue
            gap = abs((d - d0).days)
            if gap <= DATE_WINDOW_DAYS and (best is None or gap < best[0]):
                best = (gap, s, f"{row['date']} {row['test']}")
        if best is not None:
            pd_, basis = best[1], best[2]
        out["gt_h_pd"] = pd_
        out["gt_h_basis"] = basis
        if pd_ is not None:
            out["gt_h_dir"] = "exo" if pd_ > 0 else "eso" if pd_ < 0 else "ortho"
        else:
            out["gt_h_dir"] = r.get("h_dir") if isinstance(r.get("h_dir"), str) else ""
        # 수직: 사진 시점에 쓸 수 있는 값(use_for_photo=1)이 없으면 none
        v_dir = r.get("v_dir") if isinstance(r.get("v_dir"), str) else ""
        mv = self.meas[(self.meas["patient_id"] == patient_id) & (self.meas["axis"] == "V")]
        if len(mv) and not (mv["use_for_photo"] == 1).any():
            v_dir = "none"
            out["gt_v_note"] = "사진 시점 수직 편위 기록 없음 (" + str(r.get("v_note")) + ")"
        else:
            out["gt_v_pd"] = _num(r.get("v_pd"))
            out["gt_v_note"] = r.get("v_note") if isinstance(r.get("v_note"), str) else ""
        out["gt_v_dir"] = v_dir or "none"
        return out


if __name__ == "__main__":
    db = ClinicalDB()
    print(db.rec[["pdf_no", "patient_id", "sex", "age", "pdf_type", "h_ref_pd", "v_dir", "photo_state"]].to_string())
    for pid, d in [("03", "2025-11-22"), ("10", "2025-10-18"), ("10", "2026-02-28"), ("02", "2025-11-22")]:
        print(pid, d, db.photo_reference(pid, d))
