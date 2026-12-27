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
    """label_eye 에서 SAM 자리에 넣는 분할기 (segment_roi 가 있으면 SAM 경로 대신 사용).

    ckpt 여러 개 = 확률 평균 앙상블, tta = 좌우 반전 입력의 확률도 평균,
    limbus = 홍채 원을 가린 윤부 복원(limbus.fit_limbus)으로 맞춤(auto_label.label_eye 가 이 속성을 봄).
    """

    def __init__(self, ckpt, device: str | None = None, tta: bool = False, limbus: bool = False):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        ckpts = [ckpt] if isinstance(ckpt, (str, Path)) else list(ckpt)
        self.models = [load_weights(build_model(), c).to(self.device).eval() for c in ckpts]
        self.tta, self.limbus = tta, limbus
        self.name = "+".join(Path(c).stem for c in ckpts) + ("+tta" if tta else "") + ("+limbus" if limbus else "")

    @torch.no_grad()
    def probs(self, roi_bgr: np.ndarray) -> np.ndarray:
        x = to_tensor(roi_bgr)[None].to(self.device)
        xs = [x, x.flip(-1)] if self.tta else [x]
        acc = 0
        for m in self.models:
            for k, xi in enumerate(xs):
                lg = m(xi)["out"]
                lg = lg.flip(-1) if k else lg
                # 학습·평가와 같게 logit 을 ROI 크기로 늘린 뒤 softmax (모델 1개·TTA 없음이면 이전과 같은 출력)
                lg = torch.nn.functional.interpolate(lg, size=roi_bgr.shape[:2], mode="bilinear", align_corners=False)
                acc = acc + lg.softmax(1)
        return (acc / (len(self.models) * len(xs)))[0].cpu().numpy()          # (6, H, W)

    def segment_roi(self, roi_bgr: np.ndarray):
        p = self.probs(roi_bgr)
        eye = p[list(EYE_CLASSES)].sum(0) > 0.5
        iris = (p[IRIS] > 0.5) & eye
        return eye, iris


# ---------------------------------------------------------------- 스크립트 공통 옵션 (eval_periseg, phantom_check, detect_strabismus)
def add_cli(ap):
    # 기본값 = README §16.2 에서 채택한 설정(합성 편위 학습 + 시드 3개 앙상블). TTA·윤부 복원은 기준 미달로 끔
    ap.add_argument("--ps-ckpt", default="periseg_synth_fold{fold}_s{seed}.pth",
                    help="models/ 안의 가중치 이름 패턴. {fold}=0–3|all, {seed}=--ps-seeds 값 (§16.1 모델: periseg_fold{fold}.pth --ps-seeds 0)")
    ap.add_argument("--ps-seeds", type=int, nargs="+", default=[0, 1, 2], help="시드 여러 개 = 앙상블")
    ap.add_argument("--ps-tta", action="store_true", help="좌우 반전 평균 (§16.2: 채택 안 함)")
    ap.add_argument("--ps-limbus", action="store_true", help="가린 윤부 복원으로 홍채 원 맞춤 (§16.2: 채택 안 함)")


def from_cli(args, fold, root: Path) -> PeriSegmenter:
    ck = [root / "models" / args.ps_ckpt.format(fold=fold, seed=s) for s in args.ps_seeds]
    if len(set(ck)) != len(ck):
        raise SystemExit("--ps-seeds 가 여러 개면 --ps-ckpt 에 {seed} 가 있어야 함 (같은 가중치를 여러 번 읽게 됨)")
    return PeriSegmenter(ck, tta=args.ps_tta, limbus=args.ps_limbus)


def cli_config(args) -> dict:
    return dict(ps_ckpt=args.ps_ckpt, ps_seeds=list(args.ps_seeds), ps_tta=bool(args.ps_tta), ps_limbus=bool(args.ps_limbus))
