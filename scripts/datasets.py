"""PyTorch Dataset 예제 (data/csv/labels.csv 기반).

    from scripts.datasets import EyeSegDataset, StrabismusClsDataset, eye_feature_table

    seg = EyeSegDataset("train")                 # (image[3,H,W] float, mask[H,W] long)
    cls = StrabismusClsDataset("train", target="direction_id")   # 또는 gt_h_dir_id (PDF·사진 시점 기준)
    reg = DeviationRegDataset("train", target="gt_h_pd")          # 편위량(Δ) 회귀
    X, y, groups = eye_feature_table("train")    # 표 형식 측정값 (sklearn 등)

실행하면 각 Dataset 을 한 배치씩 읽어 형태를 출력한다:
    python scripts/datasets.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CSV_DIR, ROOT, SIDES, imread  # noqa: E402

try:
    import torch
    from torch.utils.data import Dataset
except ImportError:  # torch 없이도 표 데이터 함수는 사용 가능
    torch, Dataset = None, object


def load_labels(split: str | None = None, fold: int | None = None, exclude_fold: int | None = None,
                in_scope_only: bool = False) -> pd.DataFrame:
    """in_scope_only=True: 간헐성 사시 환자(대상 아님, labels.csv in_scope=0) 제외. 사시 판정 데이터셋의 기본값."""
    df = pd.read_csv(CSV_DIR / "labels.csv", encoding="utf-8-sig", dtype={"patient_id": str})
    if in_scope_only and "in_scope" in df.columns:
        df = df[df["in_scope"] == 1]
    if split is not None:
        df = df[df["split"] == split]
    if fold is not None:
        df = df[df["fold"] == fold]
    if exclude_fold is not None:
        df = df[df["fold"] != exclude_fold]
    return df.reset_index(drop=True)


def _letterbox(img, size, interp):
    """긴 변을 size 로 맞추고 짧은 변은 0 패딩 (종횡비 보존). size=None 이면 원본."""
    if size is None:
        return img
    h, w = img.shape[:2]
    k = size / max(h, w)
    nh, nw = int(round(h * k)), int(round(w * k))
    r = cv2.resize(img, (nw, nh), interpolation=interp)
    out = np.zeros((size, size) + img.shape[2:], img.dtype)
    out[:nh, :nw] = r
    return out


class EyeSegDataset(Dataset):
    """시맨틱 분할: 0 배경 1 흰자위 2 홍채 3 동공 4 주반사 5 기타반사 (255=무시, --estimated-pupil ignore 시).

    crop_eyes=True 이면 이미지 1장을 눈 2개(OD/OS) 패치로 나눠 반환 → 눈 영역 해상도 확보에 유리.
    """

    def __init__(self, split=None, size=512, crop_eyes=False, margin=0.35, transform=None, **kw):
        self.df = load_labels(split, **kw)
        self.size, self.crop_eyes, self.margin, self.transform = size, crop_eyes, margin, transform
        self.items = []
        for i, r in self.df.iterrows():
            if crop_eyes:
                for s in SIDES:
                    if r.get(f"{s}_has_eye") == 1:
                        self.items.append((i, s))
            else:
                self.items.append((i, None))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        i, side = self.items[idx]
        r = self.df.iloc[i]
        img = cv2.cvtColor(imread(ROOT / r["image_path"]), cv2.COLOR_BGR2RGB)
        mask = imread(ROOT / r["semantic_mask_path"], cv2.IMREAD_GRAYSCALE)
        if side is not None:
            x, y, w, h = (int(r[f"{side}_eye_bbox_{k}"]) for k in "xywh")
            m = int(self.margin * w)
            x0, y0 = max(0, x - m), max(0, y - m)
            x1, y1 = min(img.shape[1], x + w + m), min(img.shape[0], y + h + m)
            img, mask = img[y0:y1, x0:x1], mask[y0:y1, x0:x1]
        img = _letterbox(img, self.size, cv2.INTER_AREA)
        mask = _letterbox(mask, self.size, cv2.INTER_NEAREST)
        if self.transform is not None:           # albumentations 등: transform(image=, mask=)
            out = self.transform(image=img, mask=mask)
            img, mask = out["image"], out["mask"]
        if torch is not None and isinstance(img, np.ndarray):
            img = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
            mask = torch.from_numpy(mask.astype(np.int64))
        return img, mask


class StrabismusClsDataset(Dataset):
    """이미지 분류: target = diagnosis_id(ET/XT/XP/P/XD) | direction_id(eso0/exo1) | deviation_type_id.

    값이 -1(미분류)인 행은 자동 제외된다.
    """

    def __init__(self, split=None, target="direction_id", size=512, transform=None, **kw):
        kw.setdefault("in_scope_only", True)
        df = load_labels(split, **kw)
        self.df = df[df[target] >= 0].reset_index(drop=True)
        self.target, self.size, self.transform = target, size, transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        r = self.df.iloc[idx]
        img = cv2.cvtColor(imread(ROOT / r["image_path"]), cv2.COLOR_BGR2RGB)
        img = _letterbox(img, self.size, cv2.INTER_AREA)
        if self.transform is not None:
            img = self.transform(image=img)["image"]
        y = int(r[self.target])
        if torch is not None and isinstance(img, np.ndarray):
            img = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
        return img, y


class DeviationRegDataset(Dataset):
    """편위량 회귀: target = gt_h_pd (PDF 임상값, + 외편위 / − 내편위 Δ) | dev_h_pd (사진 측정값) 등.

    값이 없는(NaN) 행은 제외. photo_states 로 사진 시점 상태를 거를 수 있다
    (예: ("manifest", "resolved") = 사진에 보이는 상태가 확실한 것만).
    """

    def __init__(self, split=None, target="gt_h_pd", size=512, transform=None, photo_states=None, **kw):
        kw.setdefault("in_scope_only", True)
        df = load_labels(split, **kw)
        df = df[df[target].notna()]
        if photo_states is not None:
            df = df[df["gt_photo_state"].isin(photo_states)]
        self.df = df.reset_index(drop=True)
        self.target, self.size, self.transform = target, size, transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        r = self.df.iloc[idx]
        img = cv2.cvtColor(imread(ROOT / r["image_path"]), cv2.COLOR_BGR2RGB)
        img = _letterbox(img, self.size, cv2.INTER_AREA)
        if self.transform is not None:
            img = self.transform(image=img)["image"]
        y = float(r[self.target])
        if torch is not None and isinstance(img, np.ndarray):
            img = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
            y = torch.tensor(y, dtype=torch.float32)
        return img, y


FEATURES = ["iris_pos_norm", "sclera_nasal_ratio", "sclera_nasal_width_mm", "sclera_temporal_width_mm",
            "reflex_dx_nasal_mm", "reflex_dy_up_mm", "fissure_width_mm", "fissure_height_mm",
            "pupil_iris_ratio", "canthal_tilt_deg", "dev_h_pd", "dev_v_pd"]
# 이미지 단위 편위 측정값 (deviation.py)
DEV_FEATURES = ["dev_h_pd", "dev_h_reflex_pd", "dev_h_canthal_pd", "dev_h_asym_pd", "dev_h_p_od", "dev_v_pd", "dev_v_reflex_pd",
                "dev_v_canthal_pd",
                "reg_ok"]


def eye_feature_table(split=None, target="direction_id", **kw):
    """표 형식 학습용 (X, y, groups). 결측은 NaN 그대로 (HistGradientBoosting 등은 NaN 허용).

    target 이 정수 라벨(…_id)이면 −1 행 제외, 연속값(gt_h_pd 등)이면 NaN 행 제외. 간헐성 환자는 기본 제외.
    """
    kw.setdefault("in_scope_only", True)
    df = load_labels(split, **kw)
    df = df[df[target] >= 0] if target.endswith("_id") else df[df[target].notna()]
    cols = [f"{s}_{f}" for s in SIDES for f in FEATURES if f"{s}_{f}" in df.columns]
    cols += [c for c in DEV_FEATURES if c in df.columns]
    cols += [c for c in df.columns if c.startswith("asym_")] + (["ipd_mm"] if "ipd_mm" in df.columns else [])
    return df[cols].astype(float), df[target].to_numpy(), df["patient_id"].to_numpy()


if __name__ == "__main__":
    print("labels.csv:", len(load_labels()), "rows")
    for split in ("train", "val", "test"):
        print(f"  {split}: {len(load_labels(split))} images")
    seg = EyeSegDataset("train", size=512)
    x, m = seg[0]
    print("EyeSegDataset(full)  :", tuple(x.shape), tuple(m.shape), "classes", sorted(np.unique(np.asarray(m)).tolist()))
    seg_e = EyeSegDataset("train", size=256, crop_eyes=True)
    x, m = seg_e[0]
    print("EyeSegDataset(crop)  :", len(seg_e), "patches", tuple(x.shape), "classes",
          sorted(np.unique(np.asarray(m)).tolist()))
    cls = StrabismusClsDataset("train", target="direction_id")
    x, y = cls[0]
    print("StrabismusClsDataset :", len(cls), tuple(x.shape), "y =", y)
    reg = DeviationRegDataset(None, target="gt_h_pd")
    x, y = reg[0]
    print("DeviationRegDataset  :", len(reg), tuple(x.shape), "y =", float(y), "Δ")
    X, y, g = eye_feature_table()
    print("eye_feature_table    :", X.shape, "결측률 %.1f%%" % (100 * X.isna().mean().mean()))
    X, y, g = eye_feature_table(target="gt_h_pd")
    print("eye_feature_table(Δ) :", X.shape, "y 범위 %.1f..%.1f" % (y.min(), y.max()))
    if torch is not None:
        from torch.utils.data import DataLoader
        xb, mb = next(iter(DataLoader(seg, batch_size=4, shuffle=True)))
        print("DataLoader batch     :", tuple(xb.shape), tuple(mb.shape), mb.dtype)
