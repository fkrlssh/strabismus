"""눈 주위 분할 모델(DeepLabV3-ResNet101, Periorbital 데이터셋 사전학습 → 우리 라벨로 파인튜닝).

auto_label.label_eye 에서 SAM 대신 안검열(eye)·보이는 홍채(iris) 마스크를 낸다.
클래스(Periorbital, arXiv 2409.20407): 0 배경, 1 눈썹, 2 흰자위, 3 홍채, 4 눈물언덕(caruncle), 5 윗눈꺼풀.
안검열 = 흰자위 ∪ 홍채 ∪ 눈물언덕 (README §3.2: eye 는 내안각 누소구 포함).

가중치: models/periseg_*.pth (train_periseg.py 가 만든 것) 또는 Periorbital 원본 combine.pth
  https://huggingface.co/grnahass/periorbital_segmentation/resolve/main/combine.pth
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision.models.segmentation import deeplabv3_resnet101

N_CLASSES = 6
BROW, SCLERA, IRIS, CARUNCLE, LID = 1, 2, 3, 4, 5
EYE_CLASSES = (SCLERA, IRIS, CARUNCLE)
IN_SIZE = 256     # Periorbital 학습과 같게 정사각 256 으로 늘려 넣음


def build_model() -> nn.Module:
    m = deeplabv3_resnet101(weights=None, weights_backbone=None, aux_loss=False)
    m.classifier = nn.Sequential(     # Periorbital full_trainer.build_model 과 같은 머리
        nn.Conv2d(2048, 256, 3, padding=1, bias=False), nn.BatchNorm2d(256), nn.ReLU(), nn.Conv2d(256, N_CLASSES, 1))
    return m


def load_weights(model: nn.Module, path: Path | str) -> nn.Module:
    sd = torch.load(str(path), map_location="cpu", weights_only=True)
    sd = sd.get("model", sd)
    sd = {k.removeprefix("module."): v for k, v in sd.items() if not k.startswith("aux_classifier")}
    model.load_state_dict(sd)
    return model


def to_tensor(bgr: np.ndarray) -> torch.Tensor:
    """BGR uint8 → (3, 256, 256), Periorbital 과 같은 정규화 (RGB, mean 0.5 / std 0.5)."""
    rgb = cv2.cvtColor(cv2.resize(bgr, (IN_SIZE, IN_SIZE), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    return torch.from_numpy(rgb).permute(2, 0, 1).float().div(255.0).sub(0.5).div(0.5)


class PeriSegmenter:
    """label_eye 에서 SAM 자리에 넣는 분할기 (segment_roi 가 있으면 SAM 경로 대신 사용)."""

    def __init__(self, ckpt: Path | str, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = load_weights(build_model(), ckpt).to(self.device).eval()
        self.name = Path(ckpt).name

    @torch.no_grad()
    def probs(self, roi_bgr: np.ndarray) -> np.ndarray:
        x = to_tensor(roi_bgr)[None].to(self.device)
        logit = self.model(x)["out"]
        logit = torch.nn.functional.interpolate(logit, size=roi_bgr.shape[:2], mode="bilinear", align_corners=False)
        return logit.softmax(1)[0].cpu().numpy()          # (6, H, W)

    def segment_roi(self, roi_bgr: np.ndarray):
        p = self.probs(roi_bgr)
        eye = p[list(EYE_CLASSES)].sum(0) > 0.5
        iris = (p[IRIS] > 0.5) & eye
        return eye, iris
