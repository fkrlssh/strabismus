"""눈 분할 모델 파인튜닝: Periorbital 사전학습 DeepLabV3 → Periorbital 데이터 + 우리 라벨(data/labelme).

우리 라벨에는 눈썹·눈꺼풀·눈물언덕 구분이 없어 클래스 묶음으로 손실을 건다:
  눈 밖 = {배경, 눈썹, 윗눈꺼풀}, 안검열-홍채 = {흰자위, 눈물언덕}, 홍채 = {홍채}
입력은 실행 때 auto_label.label_eye 가 자르는 눈 ROI 와 같은 방식으로 만든다(라벨의 안검열·안각 기준).
평가는 환자 단위 fold(data/csv/labels.csv 의 fold)로: --fold k 는 그 fold 환자를 학습에서 뺀다.

  python scripts/train_periseg.py --fold 0 --init ~/ext/combine.pth --peri ~/ext/peri/periorbital_dataset
  python scripts/train_periseg.py --fold all ...      # 배포용(우리 53장 전부)
"""
from __future__ import annotations

import argparse
import glob
import json
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CSV_DIR, IMG_DIR, LABELME_DIR, ROOT, imread  # noqa: E402
from periseg import BROW, CARUNCLE, IRIS, LID, SCLERA, IN_SIZE, build_model, load_weights  # noqa: E402

GROUPS = [[0, BROW, LID], [SCLERA, CARUNCLE], [IRIS]]   # 우리 라벨 코드 0/1/2 → Periorbital 클래스 묶음
IGNORE = 255
MEAN = 0.5


# ---------------------------------------------------------------- 우리 라벨 → 눈 ROI 표본
def eye_roi(img, eye_poly, med, lat):
    """auto_label.label_eye 와 같은 자르기(ring=안검열 다각형). 반환: crop, (x0, y0)."""
    H, W = img.shape[:2]
    ew = float(np.linalg.norm(np.subtract(med, lat)))
    cy = eye_poly[:, 1].mean()
    x0 = int(max(0, np.floor(eye_poly[:, 0].min() - 0.35 * ew)))
    x1 = int(min(W, np.ceil(eye_poly[:, 0].max() + 0.35 * ew)))
    y0 = int(max(0, np.floor(cy - 0.55 * ew)))
    y1 = int(min(H, np.ceil(cy + 0.55 * ew)))
    return img[y0:y1, x0:x1], (x0, y0)


def roi_target(img, S, eye, scale=1.0):
    """라벨(shape 이름→shape) 한 눈 → (ROI, target uint8 {0 눈 밖, 1 안검열-홍채, 2 홍채}, (x0, y0)). 라벨이 모자라면 None."""
    need = [f"eye_{eye}", f"iris_{eye}", f"medial_canthus_{eye}", f"lateral_canthus_{eye}"]
    if not all(k in S for k in need):
        return None
    poly = np.array(S[f"eye_{eye}"]["points"], np.float64) * scale
    (cx, cy), (ex, _) = np.array(S[f"iris_{eye}"]["points"]) * scale
    med = np.array(S[f"medial_canthus_{eye}"]["points"][0]) * scale
    lat = np.array(S[f"lateral_canthus_{eye}"]["points"][0]) * scale
    crop, (x0, y0) = eye_roi(img, poly, med, lat)
    if crop.size == 0:
        return None
    h, w = crop.shape[:2]
    ss = 8   # 서브픽셀 래스터화
    eye_m = np.zeros((h * ss, w * ss), np.uint8)
    cv2.fillPoly(eye_m, [np.round((poly - [x0, y0]) * ss).astype(np.int32)], 1)
    iris_m = np.zeros_like(eye_m)
    cv2.circle(iris_m, (int(round((cx - x0) * ss)), int(round((cy - y0) * ss))), int(round(abs(ex - cx) * ss)), 1, -1)
    eye_m = cv2.resize(eye_m, (w, h), interpolation=cv2.INTER_AREA)
    iris_m = cv2.resize(iris_m, (w, h), interpolation=cv2.INTER_AREA)
    tgt = np.zeros((h, w), np.uint8)
    tgt[eye_m > 0] = 1
    tgt[(eye_m > 0) & (iris_m > 0)] = 2
    return crop, tgt, (x0, y0)


def usable_eyes(js):
    """학습에 쓸 눈: exclude 플래그·AI 검수 판독불가·윤곽불량 제외."""
    if js.get("flags", {}).get("exclude"):
        return []
    rev = js.get("ai_review", {})
    return [e for e in ("OD", "OS") if not (rev.get(e, {}).get("unreadable") or rev.get(e, {}).get("contour_bad"))]


def ours_samples(image_ids, img_dir=None, scale=1.0):
    """[(roi_bgr, target, meta)] — img_dir/scale 로 저해상도 판(700px)에도 같은 라벨을 씀."""
    out = []
    for iid in image_ids:
        js = json.load(open(LABELME_DIR / f"{iid}.json", encoding="utf-8"))
        img = imread((img_dir / f"{iid}.png") if img_dir else (IMG_DIR / f"{iid}.jpg"))
        S = {s["label"]: s for s in js["shapes"]}
        for eye in usable_eyes(js):
            rt = roi_target(img, S, eye, scale)
            if rt is not None:
                out.append((rt[0], rt[1], dict(image_id=iid, eye=eye, x0=rt[2][0], y0=rt[2][1])))
    return out


def synth_samples(image_ids, bank_dir):
    """synth_bank.py 가 만든 합성 표본 중 image_ids(학습 환자) 것만."""
    keep, out = set(image_ids), []
    meta = pd.read_csv(Path(bank_dir) / "bank.csv")
    for r in meta[meta.image_id.isin(keep)].itertuples():
        crop = imread(Path(bank_dir) / f"{r.sample}.png")
        tgt = imread(Path(bank_dir) / f"{r.sample}_t.png", cv2.IMREAD_GRAYSCALE)
        out.append((crop, tgt, dict(image_id=r.image_id, eye=r.eye)))
    return out


def peri_samples(peri_dir, max_n=None, seed=0):
    """Periorbital combined 세트: 사진을 좌/우 반으로 나눠 한 눈씩(원 저자 로더와 같음). target 0–5."""
    ms = sorted(glob.glob(f"{peri_dir}/combined_final_data/combined_output_masks/*.png"))
    random.Random(seed).shuffle(ms)
    out = []
    for m in ms[:max_n]:
        im = cv2.imread(m.replace("combined_output_masks", "combined_output_images")[:-4] + ".jpg")
        mk = cv2.imread(m, cv2.IMREAD_UNCHANGED)
        if im is None or mk is None or im.shape[:2] != mk.shape[:2]:
            continue
        hw = im.shape[1] // 2
        out += [(im[:, :hw], mk[:, :hw]), (im[:, hw:], mk[:, hw:])]
    return out


# ---------------------------------------------------------------- 증강
def augment(img, tgt, rng):
    h, w = img.shape[:2]
    if rng.random() < 0.5:
        img, tgt = img[:, ::-1], tgt[:, ::-1]
    ang = rng.uniform(-10, 10)
    sc = rng.uniform(0.85, 1.15)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, sc)
    M[:, 2] += [rng.uniform(-0.08, 0.08) * w, rng.uniform(-0.08, 0.08) * h]
    img = cv2.warpAffine(np.ascontiguousarray(img), M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    tgt = cv2.warpAffine(np.ascontiguousarray(tgt), M, (w, h), flags=cv2.INTER_NEAREST, borderValue=IGNORE)
    if rng.random() < 0.5:     # 저해상도 (700px PDF 사진 같은 경우)
        f = rng.uniform(1.5, 5.0)
        small = cv2.resize(img, (max(8, int(w / f)), max(8, int(h / f))), interpolation=cv2.INTER_AREA)
        img = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    if rng.random() < 0.5:     # JPEG 압축
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.uniform(25, 90))])
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if rng.random() < 0.3:
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.5, 1.5))
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 0] = (hsv[..., 0] + rng.uniform(-6, 6)) % 180
    hsv[..., 1] *= rng.uniform(0.7, 1.3)
    hsv[..., 2] = hsv[..., 2] * rng.uniform(0.7, 1.3) + rng.uniform(-20, 20)
    img = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)
    return img, tgt


def to_batch(items, device):
    xs, ts = [], []
    for img, tgt in items:
        rgb = cv2.cvtColor(cv2.resize(img, (IN_SIZE, IN_SIZE), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        xs.append(torch.from_numpy(rgb).permute(2, 0, 1).float().div(255.0).sub(MEAN).div(0.5))
        ts.append(torch.from_numpy(cv2.resize(tgt, (IN_SIZE, IN_SIZE), interpolation=cv2.INTER_NEAREST).astype(np.int64)))
    return torch.stack(xs).to(device), torch.stack(ts).to(device)


def grouped_logp(logits):
    lp = logits.log_softmax(1)
    return torch.stack([torch.logsumexp(lp[:, g], 1) for g in GROUPS], 1)


# ---------------------------------------------------------------- 평가: 우리 표본에서 IoU
@torch.no_grad()
def eval_ours(model, samples, device):
    model.eval()
    inter, union = np.zeros(2), np.zeros(2)
    for crop, tgt, _ in samples:
        x, _ = to_batch([(crop, tgt)], device)
        lg = F.interpolate(model(x)["out"], size=tgt.shape, mode="bilinear", align_corners=False)
        g = grouped_logp(lg).argmax(1)[0].cpu().numpy()
        for k, (pm, tm) in enumerate([(g >= 1, tgt >= 1), (g == 2, tgt == 2)]):
            v = tgt != IGNORE
            inter[k] += (pm & tm & v).sum()
            union[k] += ((pm | tm) & v).sum()
    model.train()
    return dict(eye_iou=float(inter[0] / max(1, union[0])), iris_iou=float(inter[1] / max(1, union[1])))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fold", default="all", help="0–3 = 그 fold 환자를 학습에서 뺌, all = 전부 학습")
    ap.add_argument("--init", required=True, help="Periorbital combine.pth")
    ap.add_argument("--peri", required=True, help="periorbital_dataset 폴더")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--ours-frac", type=float, default=0.5, help="배치 중 우리 표본 비율")
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--synth-dir", default=None, help="synth_bank.py 출력 폴더 (학습 환자 것만 씀)")
    ap.add_argument("--synth-frac", type=float, default=0.5, help="우리 표본 중 합성 표본 비율")
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    cv2.setNumThreads(1)          # 여러 fold 를 한 서버에서 동시에 돌릴 때 CPU 과부하 방지
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    lab = pd.read_csv(CSV_DIR / "labels.csv", dtype={"patient_id": str})
    if args.fold == "all":
        tr_ids, te_ids = lab.image_id.tolist(), []
    else:
        k = int(args.fold)
        tr_ids, te_ids = lab.image_id[lab.fold != k].tolist(), lab.image_id[lab.fold == k].tolist()
    ours_tr, ours_te = ours_samples(tr_ids), ours_samples(te_ids)
    synth_tr = synth_samples(tr_ids, args.synth_dir) if args.synth_dir else []
    assert not set(m["image_id"] for *_, m in synth_tr) & set(te_ids), "평가 fold 환자의 합성 표본이 섞임"
    peri = peri_samples(args.peri)
    peri_val = peri[:200]
    peri = peri[200:]
    print(f"fold={args.fold}: ours train {len(ours_tr)} eyes (+{len(synth_tr)} synthetic) / held-out {len(ours_te)} eyes, "
          f"periorbital {len(peri)} half-images", flush=True)

    model = load_weights(build_model(), args.init).to(device)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps, pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    if ours_te:
        print("before", eval_ours(model, ours_te, device), flush=True)
    n_ours = int(round(args.bs * args.ours_frac))
    t0 = time.time()
    for step in range(1, args.steps + 1):
        bo = [augment(*rng.choice(synth_tr if synth_tr and rng.random() < args.synth_frac else ours_tr)[:2], rng)
              for _ in range(n_ours)]
        bp = [augment(*rng.choice(peri), rng) for _ in range(args.bs - n_ours)]
        xo, to_ = to_batch(bo, device)
        xp, tp = to_batch(bp, device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            lg = model(torch.cat([xo, xp]))["out"]
        lg = F.interpolate(lg.float(), size=(IN_SIZE, IN_SIZE), mode="bilinear", align_corners=False)
        loss_o = F.nll_loss(grouped_logp(lg[:n_ours]), to_, ignore_index=IGNORE)
        loss_p = F.cross_entropy(lg[n_ours:], tp, ignore_index=IGNORE)
        loss = loss_o + loss_p
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        if step % 250 == 0 or step == args.steps:
            msg = f"step {step} loss ours {loss_o.item():.3f} peri {loss_p.item():.3f} ({time.time() - t0:.0f}s)"
            if ours_te and step % 1000 == 0:
                msg += f" held-out {eval_ours(model, ours_te, device)}"
            print(msg, flush=True)
    out = Path(args.out or ROOT / "models" / (f"periseg_synth_fold{args.fold}_s{args.seed}.pth" if args.synth_dir
                                              else f"periseg_fold{args.fold}_s{args.seed}.pth"))
    torch.save(model.state_dict(), out)
    res = dict(fold=args.fold, steps=args.steps, seed=args.seed, synth_dir=args.synth_dir, synth_frac=args.synth_frac,
               n_synth=len(synth_tr), held_out=eval_ours(model, ours_te, device) if ours_te else None,
               peri_val_grouped=eval_ours(model, [(a, np.where(np.isin(b, [0, BROW, LID]), 0, np.where(b == IRIS, 2, 1)).astype(np.uint8), None) for a, b in peri_val], device))
    print("final", json.dumps(res), flush=True)
    json.dump(res, open(out.with_suffix(".json"), "w"), indent=1)


if __name__ == "__main__":
    main()
