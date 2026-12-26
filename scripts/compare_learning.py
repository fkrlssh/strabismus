"""학습 vs 비학습 비교 (공개 데이터 + 우리 임상 사진).

질문: 공개 사시 사진으로 학습한 모델이, 학습 없이 기하·반사로 재는 현재 방법보다 '우리 대상'(동아시아 소아, 고정 촬영)에서 나은가?

데이터 (scripts/external_data.py 로 준비)
  kaggle    Kaggle STRABISMUS 509장 (ESO/EXO/HYPER/HYPO/NORMAL, 웹 수집 눈 띠 크롭, 인종 혼합) ― 학습에 쓸 수 있는 유일한 공개 라벨 데이터
  aaf_kids  All-Age-Faces 2–12세 (대부분 동아시아인, 사시 라벨 없음) ― 정상 추정 대조군 → 위양성률
  clinical  우리 사진 중 대상 환자(간헐성 제외)이면서 사진 시점 상태를 아는 6명 16장
            02 내사시(현성), 11·12 외편위 / 03 회복·09·10 사위(사진 시점 정렬 = 정상)
            01 은 제외: PDF 내편위 19.5Δ 이지만 사진 시점 상태 기록이 없고 반사 7장은 정렬로 나와 정답이 모호

방법
  비학습  geometry    deviation.py 그대로 (내안각 기하 + 양안 가설 + 반사). 보정값은 우리 정렬 사진에서만 추정, 외부 데이터 미사용.
                      임상 사진은 deviation_new_subject.csv (그 환자를 뺀 보정, 환자 편향 보정 없음) 결과.
  학습    meta        사진 크기·가로세로비·밝기·색·선명도 12개로 학습한 랜덤포레스트 ― 눈을 전혀 안 보는 '지름길' 탐지용
          probe       ImageNet ResNet-50 고정 특징 + 로지스틱 회귀 (가벼운 학습, 파라미터 ≈1만)
          finetune    ImageNet ResNet-18 전체 미세조정 15 epoch + 증강 (공개 논문·노트북의 통상 방식, 파라미터 1,100만)
          finetune+AAF  위와 같되 AAF 동아시아 정상 소아를 겹마다 220명 NORMAL 로 추가 (공개 데이터로 할 수 있는 최선)
          hyb         비학습 기하값(S, D, V)과 그 절댓값 6개로 로지스틱 회귀 (판정 경계만 공개 라벨로 학습)
  학습 모델은 Kaggle 5겹 교차검증(층화)으로 평가하고, 외부 적용은 5개 겹 모델 평균(앙상블)으로 한다.
  HYPER/HYPO 는 편위안(주시안)을 모르면 같은 상태라 VERT 로 합쳐 4클래스(ESO/EXO/VERT/NORMAL)로 비교한다.

실행
    python -I scripts/compare_learning.py              # 전체 (특징·기하는 캐시 사용)
    python -I scripts/compare_learning.py --regeom     # 기하 측정 다시 계산 (보정값을 바꿨을 때)
산출: outputs/compare_learning/predictions.csv, summary.md
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CSV_DIR, HVID_MM, ROOT, imread, load_json  # noqa: E402
from deviation import a0_age_offset_mm, finalize, load_cal, raw_measure  # noqa: E402
from external_data import WORK_DIR  # noqa: E402

OUT_DIR = ROOT / "outputs" / "compare_learning"
W_R50 = ROOT / "models" / "resnet50-11ad3fa6.pth"      # torchvision IMAGENET1K_V2
W_R18 = ROOT / "models" / "resnet18-f37072fd.pth"      # torchvision IMAGENET1K_V1
C5 = ["ESO", "EXO", "HYPER", "HYPO", "NORMAL"]
C4 = ["ESO", "EXO", "VERT", "NORMAL"]
TO4 = {"ESO": "ESO", "EXO": "EXO", "HYPER": "VERT", "HYPO": "VERT", "NORMAL": "NORMAL", "VERT": "VERT"}
IN_H, IN_W = 128, 448
SEED = 0
N_FOLD = 5
N_AAF_ADD = 220            # fta: 겹마다 학습에 넣는 AAF 정상 소아 수 (Kaggle NORMAL 의 약 2.5배)
CLIN_TRUTH = {"02": "ESO", "11": "EXO", "12": "EXO", "03": "NORMAL", "09": "NORMAL", "10": "NORMAL"}
GEO_KEEP = ["dev_ok", "dev_reason", "dev_h_pd", "dev_v_pd", "dev_h_type", "dev_v_type", "dev_h_conf", "dev_h_sigma_pd",
            "dev_h_canthal_pd", "dev_h_asym_pd", "dev_h_reflex_pd", "dev_v_canthal_pd", "reg_ok", "px_per_mm", "qc_warn",
            "OD_iris_a_temporal_mm", "OS_iris_a_temporal_mm", "OD_iris_y_up_mm", "OS_iris_y_up_mm",
            "OD_v_constrained", "OS_v_constrained"]
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


# ============================================================ 데이터
def load_sets() -> pd.DataFrame:
    idx = pd.read_csv(WORK_DIR / "index.csv", encoding="utf-8-sig")
    idx["json"] = [str(WORK_DIR / "labelme" / d / f"{e}.json") for d, e in zip(idx["dataset"], idx["ext_id"])]
    idx["patient_id"] = ""
    clin = pd.read_csv(CSV_DIR / "deviation_new_subject.csv", encoding="utf-8-sig", dtype={"patient_id": str})
    clin["patient_id"] = clin["patient_id"].str.zfill(2)
    clin = clin[clin["patient_id"].isin(CLIN_TRUTH)]
    c = pd.DataFrame(dict(ext_id=clin["image_id"], dataset="clinical", label=clin["patient_id"].map(CLIN_TRUTH),
                          age=clin["age"] if "age" in clin else np.nan, path="", json="", patient_id=clin["patient_id"]))
    df = pd.concat([idx, c], ignore_index=True)
    df["crop"] = [str(WORK_DIR / "crops" / d / f"{e}.jpg") for d, e in zip(df["dataset"], df["ext_id"])]
    df["has_crop"] = [Path(p).exists() for p in df["crop"]]
    df["truth4"] = df["label"].map(TO4)          # AAF(NORMAL_PRESUMED) → NaN
    return df


def geometry(df: pd.DataFrame, cal: dict, recompute=False) -> pd.DataFrame:
    """비학습 판정. 외부 사진은 자동 라벨 → raw_measure → finalize, 임상 사진은 새 사람(LOPO) 결과."""
    cache = WORK_DIR / "geometry.csv"
    ext = df[df["dataset"] != "clinical"]
    if cache.exists() and not recompute:
        g = pd.read_csv(cache, encoding="utf-8-sig")
        if set(ext["ext_id"]) <= set(g["ext_id"]):
            g = g[g["ext_id"].isin(ext["ext_id"])]
        else:
            g = None
    else:
        g = None
    if g is None:
        rows = []
        for r in ext.itertuples():
            js = load_json(Path(r.json))
            o = finalize({**raw_measure(js, imread(r.path) if js.get("shapes") else None, cal), "age": r.age}, cal)  # 나이 모름(NaN) → σ 확대
            rows.append(dict(ext_id=r.ext_id, **{k: o.get(k) for k in GEO_KEEP}))
        g = pd.DataFrame(rows)
        g.to_csv(cache, index=False, encoding="utf-8-sig")
    clin = pd.read_csv(CSV_DIR / "deviation_new_subject.csv", encoding="utf-8-sig")
    clin = clin.rename(columns={"image_id": "ext_id"})[["ext_id"] + [k for k in GEO_KEEP if k in clin.columns]]
    g = pd.concat([g, clin[clin["ext_id"].isin(df["ext_id"])]], ignore_index=True)
    g["iris_r_px"] = pd.to_numeric(g["px_per_mm"], errors="coerce") * HVID_MM / 2
    return g


def geo_class(o, cal):
    """비학습 판정 → 4클래스 + 연속 점수(정상범위 경계 배수: 1 이상이면 사시 판정)."""
    if not o.get("dev_ok") or pd.isna(o.get("dev_h_pd")):
        return None, np.nan
    H, V, vt = float(o["dev_h_pd"]), float(o["dev_v_pd"]), o["dev_v_type"]
    zh = abs(H) / cal["normal_h_pd"]
    zv = abs(V) / cal["normal_v_pd"] if vt in ("hyper", "hypo", "ortho") else 0.0
    vert = vt in ("hyper", "hypo")
    if o["dev_h_type"] == "ortho" and not vert:
        return "NORMAL", max(zh, zv)
    if o["dev_h_type"] != "ortho" and (not vert or zh >= zv):
        return ("EXO" if H > 0 else "ESO"), max(zh, zv)
    return "VERT", max(zh, zv)


def letterbox(img):
    h, w = img.shape[:2]
    k = min(IN_W / w, IN_H / h)
    nw, nh = max(1, round(w * k)), max(1, round(h * k))
    r = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
    t, l = (IN_H - nh) // 2, (IN_W - nw) // 2
    out = cv2.copyMakeBorder(r, t, IN_H - nh - t, l, IN_W - nw - l, cv2.BORDER_REPLICATE)
    return np.ascontiguousarray(out[:, :, ::-1])          # RGB uint8


def to_tensor(batch_rgb):
    import torch
    x = (np.stack(batch_rgb).astype(np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(x.transpose(0, 3, 1, 2))


def load_crops(paths):
    return [letterbox(imread(p)) for p in paths]


# ============================================================ 학습 모델
def meta_features(paths):
    """눈 내용과 무관한 사진 속성: 크기, 가로세로비, 압축률, 색, 밝기, 선명도."""
    rows = []
    for p in paths:
        img = imread(p)
        h, w = img.shape[:2]
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        lap = cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
        rows.append([h, w, w / h, np.log(Path(p).stat().st_size / (h * w)), *img.reshape(-1, 3).mean(0),
                     *img.reshape(-1, 3).std(0), hsv[..., 1].mean(), np.log1p(lap)])
    return np.array(rows, np.float64)


def r50_features(imgs, device):
    import torch
    import torchvision
    m = torchvision.models.resnet50()
    m.load_state_dict(torch.load(W_R50, weights_only=True))
    m.fc = torch.nn.Identity()
    m.eval().to(device)
    out = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
        for i in range(0, len(imgs), 32):
            x = to_tensor(imgs[i:i + 32]).to(device)
            out.append(((m(x) + m(x.flip(-1))) / 2).float().cpu().numpy())
    return np.concatenate(out)


def probe_model():
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GridSearchCV, StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, class_weight="balanced"))
    return GridSearchCV(pipe, {"logisticregression__C": [1e-3, 1e-2, 1e-1, 1.0]},
                        cv=StratifiedKFold(4, shuffle=True, random_state=SEED), scoring="balanced_accuracy")


def _augment(img, rng):
    h, w = img.shape[:2]
    s = rng.uniform(0.9, 1.1)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-5, 5), s)
    M[:, 2] += rng.uniform(-0.04, 0.04, 2) * (w, h)
    x = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    if rng.random() < 0.5:
        x = x[:, ::-1]
    x = (x - x.mean()) * rng.uniform(0.7, 1.3) + x.mean() * rng.uniform(0.7, 1.3)
    g = x.mean(2, keepdims=True)
    x = g + (x - g) * (0.0 if rng.random() < 0.1 else rng.uniform(0.7, 1.3))
    return np.clip(x, 0, 255).astype(np.uint8)


def finetune(imgs, y, device, epochs=15, seed=SEED):
    import torch
    import torchvision
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    m = torchvision.models.resnet18()
    m.load_state_dict(torch.load(W_R18, weights_only=True))
    m.fc = torch.nn.Linear(512, len(C5))
    m.to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=1e-4)
    steps = epochs * int(np.ceil(len(imgs) / 32))
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-4, total_steps=steps, pct_start=0.15)
    lossf = torch.nn.CrossEntropyLoss(label_smoothing=0.1)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    yt = torch.tensor(y)
    for _ in range(epochs):
        m.train()
        for b in np.array_split(rng.permutation(len(imgs)), int(np.ceil(len(imgs) / 32))):
            x = to_tensor([_augment(imgs[i], rng) for i in b]).to(device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
                loss = lossf(m(x), yt[b].to(device))
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sch.step()
    return m.eval()


def predict(m, imgs, device):
    import torch
    out = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
        for i in range(0, len(imgs), 64):
            x = to_tensor(imgs[i:i + 64]).to(device)
            out.append(((m(x).float().softmax(1) + m(x.flip(-1)).float().softmax(1)) / 2).cpu().numpy())
    return np.concatenate(out)


def to4(prob5):
    p = np.asarray(prob5)
    p4 = np.stack([p[:, 0], p[:, 1], p[:, 2] + p[:, 3], p[:, 4]], 1)
    return [C4[i] for i in p4.argmax(1)], 1 - p4[:, 3]


# ============================================================ 지표
def cls_metrics(t4, p4, score=None):
    t4, p4 = np.asarray(t4, object), np.asarray(p4, object)
    ok = np.array([p is not None and p == p for p in p4])          # 판정 불가(None/NaN) 제외
    n_all = len(t4)
    t4, p4 = t4[ok], p4[ok]
    if not len(t4):
        return dict(n=0, n_all=n_all)
    from sklearn.metrics import f1_score, roc_auc_score
    bt, bp = t4 != "NORMAL", p4 != "NORMAL"
    m = dict(n=int(len(t4)), n_all=n_all, acc4=float(np.mean(t4 == p4)),
             macro_f1=float(f1_score(t4, p4, labels=[c for c in C4 if c in set(t4)], average="macro", zero_division=0)),
             sens=float(bp[bt].mean()) if bt.any() else np.nan, spec=float((~bp[~bt]).mean()) if (~bt).any() else np.nan)
    hz = np.isin(t4, ["ESO", "EXO"]) & np.isin(p4, ["ESO", "EXO"])     # 수평 사시를 수평으로 본 것 중 방향(내/외) 정답률
    m["eso_exo_acc"] = float(np.mean(t4[hz] == p4[hz])) if hz.any() else np.nan
    m["n_dir"] = int(hz.sum())
    if score is not None and bt.any() and (~bt).any():
        s = np.asarray(score, float)[ok]
        m["auc"] = float(roc_auc_score(bt, s)) if np.isfinite(s).all() else np.nan
    return m


def fmt(m, keys=("n", "acc4", "macro_f1", "sens", "spec", "auc", "eso_exo_acc")):
    out = []
    for k in keys:
        v = m.get(k, np.nan)
        out.append("-" if v is None or (isinstance(v, float) and not np.isfinite(v)) else
                   (f"{v}" if k == "n" else f"{100 * v:.0f}%" if k != "auc" else f"{v:.2f}"))
    return out


# ============================================================ 실행
def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--regeom", action="store_true", help="기하 측정 다시 계산")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--summary-only", action="store_true", help="저장된 predictions.csv 로 summary.md 만 다시 (학습 없음)")
    args = ap.parse_args()
    if args.summary_only:
        df = pd.read_csv(OUT_DIR / "predictions.csv", encoding="utf-8-sig", dtype={"patient_id": str})
        clin = pd.read_csv(CSV_DIR / "deviation_new_subject.csv", encoding="utf-8-sig")
        if "age" in clin:                       # 이전 실행의 임상 행에는 나이가 비어 있을 수 있음
            age = dict(zip(clin["image_id"], clin["age"]))
            m = df["dataset"] == "clinical"
            df.loc[m, "age"] = df.loc[m, "ext_id"].map(age)
        info = json.loads((OUT_DIR / "train_info.json").read_text(encoding="utf-8"))
        write_summary(df, info, load_cal())
        return
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cal = load_cal()
    df = load_sets()
    print("데이터:", df.groupby(["dataset", "label"]).size().to_dict())

    # ---- 비학습
    t = time.perf_counter()
    g = geometry(df, cal, args.regeom)
    df = df.merge(g, on="ext_id", how="left")
    gc = [geo_class(r, cal) for r in df.to_dict("records")]
    df["geo_pred"], df["geo_score"] = [a for a, _ in gc], [b for _, b in gc]
    print(f"기하 {time.perf_counter() - t:.0f}s")

    # ---- 학습: 입력 준비
    kag = df[(df["dataset"] == "kaggle") & df["has_crop"]].reset_index()
    oth = df[(df["dataset"] != "kaggle") & df["has_crop"]].reset_index()
    t = time.perf_counter()
    k_imgs, o_imgs = load_crops(kag["crop"]), load_crops(oth["crop"])
    y5 = np.array([C5.index(v) for v in kag["label"]])
    print(f"크롭 로드 {time.perf_counter() - t:.0f}s  kaggle {len(k_imgs)} / 외부 적용 {len(o_imgs)}")
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import StratifiedKFold
    folds = list(StratifiedKFold(N_FOLD, shuffle=True, random_state=SEED).split(np.zeros(len(y5)), y5))

    # meta (지름길): Kaggle 원본 파일 속성만
    Xm = meta_features(kag["path"])
    pm = np.zeros((len(kag), len(C5)))
    for tr, te in folds:
        rf = RandomForestClassifier(500, min_samples_leaf=2, random_state=SEED, n_jobs=-1).fit(Xm[tr], y5[tr])
        pm[te] = rf.predict_proba(Xm[te])

    # probe: ResNet-50 고정 특징
    fc = WORK_DIR / "features_resnet50.npz"
    ids = np.r_[kag["ext_id"], oth["ext_id"]]
    if fc.exists() and list(np.load(fc, allow_pickle=True)["ids"]) == list(ids):
        F = np.load(fc, allow_pickle=True)["F"]
    else:
        t = time.perf_counter()
        F = r50_features(k_imgs + o_imgs, device)
        np.savez(fc, F=F, ids=ids)
        print(f"ResNet-50 특징 {time.perf_counter() - t:.0f}s")
    Fk, Fo = F[:len(kag)], F[len(kag):]
    pp = np.zeros((len(kag), len(C5)))
    probe_train_acc, probe_C = [], []
    for tr, te in folds:
        gs = probe_model().fit(Fk[tr], y5[tr])
        pp[te] = gs.predict_proba(Fk[te])
        probe_train_acc.append(float((gs.predict(Fk[tr]) == y5[tr]).mean()))
        probe_C.append(gs.best_params_["logisticregression__C"])
    gs_all = probe_model().fit(Fk, y5)
    po = gs_all.predict_proba(Fo)

    # finetune: ResNet-18, 겹마다 학습 → 겹 밖 예측 + 외부 적용(5개 평균)
    pf = np.zeros((len(kag), len(C5)))
    fo = np.zeros((len(oth), len(C5)))
    ft_train_acc = []
    t = time.perf_counter()
    mdir = WORK_DIR / "models"
    mdir.mkdir(parents=True, exist_ok=True)
    import torchvision
    for k, (tr, te) in enumerate(folds):
        mp = mdir / f"ft_resnet18_fold{k}_e{args.epochs}_n{len(kag)}.pt"
        if mp.exists():                      # 같은 겹·epoch·데이터 수면 저장된 모델 재사용 (학습 결과 동일)
            m = torchvision.models.resnet18()
            m.fc = torch.nn.Linear(512, len(C5))
            m.load_state_dict(torch.load(mp, weights_only=True))
            m = m.to(device).eval()
        else:
            m = finetune([k_imgs[i] for i in tr], y5[tr], device, args.epochs, seed=SEED + k)
            torch.save(m.state_dict(), mp)
        pf[te] = predict(m, [k_imgs[i] for i in te], device)
        ft_train_acc.append(float((predict(m, [k_imgs[i] for i in tr], device).argmax(1) == y5[tr]).mean()))
        fo += predict(m, o_imgs, device) / N_FOLD
        print(f"  finetune 겹 {k + 1}/{N_FOLD}: 학습 정확도 {ft_train_acc[-1]:.2f}  ({time.perf_counter() - t:.0f}s)")
    t_ft_train = (time.perf_counter() - t) / N_FOLD
    tf = mdir / "train_time.json"
    if t_ft_train > 30:
        tf.write_text(json.dumps({"t_ft_train_fold_s": t_ft_train}), encoding="utf-8")
    elif tf.exists():
        t_ft_train = json.loads(tf.read_text(encoding="utf-8"))["t_ft_train_fold_s"]

    # fta: 공개 데이터로 할 수 있는 최선 ― Kaggle + AAF 동아시아 정상 소아를 NORMAL 로 추가해 학습.
    #      AAF 소아는 5겹으로 나눠 학습에 안 쓴 겹에서 위양성을 잰다. 임상·성인은 5개 겹 모델 평균.
    ak = np.flatnonzero((oth["dataset"] == "aaf_kids").to_numpy())
    a_fold = np.random.default_rng(SEED).permutation(len(ak)) % N_FOLD
    other = (oth["dataset"] != "aaf_kids").to_numpy()
    pfa = np.zeros((len(kag), len(C5)))
    foa = np.zeros((len(oth), len(C5)))
    fta_train_acc = []
    t = time.perf_counter()
    for k, (tr, te) in enumerate(folds):
        a_tr = ak[a_fold != k]
        a_tr = np.random.default_rng(SEED + k).choice(a_tr, min(len(a_tr), N_AAF_ADD), replace=False)
        y_tr = np.r_[y5[tr], np.full(len(a_tr), C5.index("NORMAL"))]
        mp = mdir / f"fta_resnet18_fold{k}_e{args.epochs}_n{len(kag)}_a{len(ak)}.pt"
        if mp.exists():
            m2 = torchvision.models.resnet18()
            m2.fc = torch.nn.Linear(512, len(C5))
            m2.load_state_dict(torch.load(mp, weights_only=True))
            m2 = m2.to(device).eval()
        else:
            m2 = finetune([k_imgs[i] for i in tr] + [o_imgs[i] for i in a_tr], y_tr, device, args.epochs, seed=SEED + 10 + k)
            torch.save(m2.state_dict(), mp)
        pfa[te] = predict(m2, [k_imgs[i] for i in te], device)
        fta_train_acc.append(float((predict(m2, [k_imgs[i] for i in tr] + [o_imgs[i] for i in a_tr], device).argmax(1)
                                    == y_tr).mean()))
        po_k = predict(m2, o_imgs, device)
        foa[other] += po_k[other] / N_FOLD
        foa[ak[a_fold == k]] = po_k[ak[a_fold == k]]
        print(f"  finetune+AAF 겹 {k + 1}/{N_FOLD}: 학습 정확도 {fta_train_acc[-1]:.2f}  ({time.perf_counter() - t:.0f}s)")

    # hyb: 비학습 기하값(S, D, V)과 절댓값 6개 → 로지스틱 회귀 (판정 경계만 공개 라벨로 학습)
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    gcols = ["dev_h_canthal_pd", "dev_h_asym_pd", "dev_v_canthal_pd"]

    def gfeat(d):
        X = d[gcols].apply(pd.to_numeric, errors="coerce").to_numpy()
        return np.c_[X, np.abs(X)]
    kmask = (kag["dev_ok"] == 1) & kag[gcols].notna().all(1)
    kg = np.flatnonzero(kmask.to_numpy())
    ph = np.full((len(kag), len(C5)), np.nan)
    hyb = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))  # noqa: E731
    for tr, te in folds:
        tr, te = np.intersect1d(tr, kg), np.intersect1d(te, kg)
        ph[te] = hyb().fit(gfeat(kag.iloc[tr]), y5[tr]).predict_proba(gfeat(kag.iloc[te]))
    hyb_all = hyb().fit(gfeat(kag.iloc[kg]), y5[kg])
    om = ((oth["dev_ok"] == 1) & oth[gcols].notna().all(1)).to_numpy()
    pho = np.full((len(oth), len(C5)), np.nan)
    pho[om] = hyb_all.predict_proba(gfeat(oth[om]))

    # ---- 속도 (사진 1장, 배치 1)
    sample = o_imgs[:50] if len(o_imgs) >= 50 else k_imgs[:50]
    t = time.perf_counter()
    for im in sample:
        predict(m, [im], device)
    t_ft = (time.perf_counter() - t) / len(sample)
    t = time.perf_counter()
    for im in sample:
        gs_all.predict_proba(r50_feat_single(im, device))
    t_pr = (time.perf_counter() - t) / len(sample)

    # ---- 결과 모으기
    for name, pk, pz in (("meta", pm, None), ("probe", pp, po), ("ft", pf, fo), ("fta", pfa, foa), ("hyb", ph, pho)):
        for part, p in ((kag, pk), (oth, pz)):
            if p is None:
                continue
            ok = np.isfinite(p).all(1)
            lab, sc = to4(np.where(ok[:, None], p, 0.2))
            df.loc[part["index"][ok], f"{name}_pred"] = np.array(lab, object)[ok]
            df.loc[part["index"][ok], f"{name}_score"] = sc[ok]
    keep = ["ext_id", "dataset", "label", "truth4", "age", "patient_id", "has_crop", "iris_r_px", "dev_ok", "dev_h_pd",
            "dev_v_pd", "dev_h_type", "dev_v_type", "dev_h_conf", "reg_ok", "geo_pred", "geo_score",
            "meta_pred", "meta_score", "probe_pred", "probe_score", "ft_pred", "ft_score", "fta_pred", "fta_score",
            "hyb_pred", "hyb_score", "OD_iris_a_temporal_mm", "OS_iris_a_temporal_mm"]
    df[keep].to_csv(OUT_DIR / "predictions.csv", index=False, encoding="utf-8-sig")
    info = dict(probe_train_acc=probe_train_acc, probe_C=probe_C, probe_C_all=gs_all.best_params_,
                ft_train_acc=ft_train_acc, fta_train_acc=fta_train_acc, n_aaf_add_per_fold=N_AAF_ADD,
                t_ft_train_fold_s=round(t_ft_train, 1), t_ft_infer_s=round(t_ft, 4),
                t_probe_infer_s=round(t_pr, 4), epochs=args.epochs, device=device)
    (OUT_DIR / "train_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    write_summary(df, info, cal)


_R50 = {}


def r50_feat_single(im, device):
    import torch
    import torchvision
    if "m" not in _R50:
        m = torchvision.models.resnet50()
        m.load_state_dict(torch.load(W_R50, weights_only=True))
        m.fc = torch.nn.Identity()
        _R50["m"] = m.eval().to(device)
    m = _R50["m"]
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
        x = to_tensor([im]).to(device)
        return ((m(x) + m(x.flip(-1))) / 2).float().cpu().numpy()


def write_summary(df, info, cal):
    L = []
    meth = [("geo", "비학습 (기하+반사)"), ("meta", "학습: 사진 속성만 (지름길)"), ("probe", "학습: ResNet-50 고정+선형"),
            ("ft", "학습: ResNet-18 미세조정"), ("fta", "학습: ResNet-18 + AAF 정상 소아 추가"), ("hyb", "학습: 기하값 6개+로지스틱")]
    ext = [m for m in meth if m[0] != "meta"]
    hdr = "| 방법 | n | 4클래스 정확도 | macro-F1 | 민감도 | 특이도 | AUC | 내/외 구분 |"
    sep = "|---|---|---|---|---|---|---|---|"

    k = df[df["dataset"] == "kaggle"]
    L += ["## 1. Kaggle 509장 (학습 모델은 5겹 교차검증 겹 밖 예측, 비학습은 학습 없음)", "", hdr, sep]
    for c, nm in meth:
        m = cls_metrics(k["truth4"], k[f"{c}_pred"], k[f"{c}_score"])
        L.append(f"| {nm} | " + " | ".join(fmt(m)) + " |")
    ng = int(k["geo_pred"].notna().sum())
    L += ["", f"비학습 판정 가능 {ng}/{len(k)}장 (얼굴·눈 검출 + 홍채 라벨 성공). 다수 클래스 비율(우연 수준) "
              f"{100 * k['truth4'].value_counts(normalize=True).max():.0f}%.",
          "내/외 구분 = 실제 수평 사시를 수평 사시로 예측한 것 중 방향(내/외)이 맞은 비율 (우연 50%).",
          f"학습 정확도(겹 안) ResNet-18 {np.mean(info['ft_train_acc']):.2f} / +AAF {np.mean(info['fta_train_acc']):.2f} / "
          f"ResNet-50+선형 {np.mean(info['probe_train_acc']):.2f}", ""]
    for c, nm in meth:
        s = k[k[f"{c}_pred"].notna()]
        cm = pd.crosstab(s["truth4"], s[f"{c}_pred"]).reindex(index=C4, columns=C4, fill_value=0)
        L += [f"혼동행렬 {nm} (행=정답, 열=예측)", "", "| | " + " | ".join(C4) + " |", "|---" * 5 + "|"]
        L += [f"| {i} | " + " | ".join(str(int(v)) for v in row) + " |" for i, row in cm.iterrows()] + [""]

    c_ = df[df["dataset"] == "clinical"]
    L += ["## 2. 우리 임상 사진 (대상 환자 6명 16장: 02 내사시, 11·12 외편위, 03·09·10 정상) ― 학습 모델은 공개 데이터로만 학습", "",
          hdr, sep]
    for c, nm in ext:
        m = cls_metrics(c_["truth4"], c_[f"{c}_pred"], c_[f"{c}_score"])
        L.append(f"| {nm} | " + " | ".join(fmt(m)) + " |")
    L += ["", "| 사진 | 정답 | 비학습 | ResNet-50+선형 | ResNet-18 | ResNet-18+AAF | 기하값+로지스틱 |", "|---|---|---|---|---|---|---|"]
    cell = lambda p, s: f"{p} ({s:.2f})" if isinstance(p, str) else "-"  # noqa: E731
    for r in c_.sort_values("ext_id").itertuples():
        g = f"{r.geo_pred} ({r.dev_h_pd:+.0f}Δ)" if isinstance(r.geo_pred, str) else "-"
        L.append(f"| {r.ext_id} | {r.truth4} | {g} | {cell(r.probe_pred, r.probe_score)} | {cell(r.ft_pred, r.ft_score)} | "
                 f"{cell(r.fta_pred, r.fta_score)} | {cell(r.hyb_pred, r.hyb_score)} |")
    L.append("")

    a = df[df["dataset"].isin(["aaf_kids", "aaf_adults"])].copy()
    a["rbin"] = pd.cut(a["iris_r_px"], [0, 10, 1e9], right=False, labels=["<10", ">=10"])
    kids = a["dataset"] == "aaf_kids"
    L += ["## 3. All-Age-Faces (정상 추정, 대부분 동아시아인) ― 사시로 판정한 비율 = 위양성률 상한", "",
          "ResNet-18+AAF 는 학습에 쓰지 않은 겹의 AAF 소아로 잰 값.", "",
          "| 방법 | 소아 2–12세 | 2–6세 | 7–12세 | 소아 홍채 <10px | 소아 ≥10px | 성인 18–50세 |", "|---|---|---|---|---|---|---|"]

    def fpr(s):
        s = s[s.notna()]
        return f"{100 * (s != 'NORMAL').mean():.0f}% (n={len(s)})" if len(s) else "-"
    for c, nm in ext:
        p = a[f"{c}_pred"]
        L.append(f"| {nm} | {fpr(p[kids])} | {fpr(p[kids & (a['age'] <= 6)])} | {fpr(p[kids & (a['age'] >= 7)])} | "
                 f"{fpr(p[kids & (a['rbin'] == '<10')])} | {fpr(p[kids & (a['rbin'] == '>=10')])} | {fpr(p[~kids])} |")
    hi = a[kids & a["dev_h_conf"].isin(["medium", "high"]) & a["geo_pred"].notna()]
    L += ["", f"비학습 중 신뢰도 medium 이상(저해상도 경고가 없거나 다른 근거가 강한 사진)만: {fpr(hi['geo_pred'])}", ""]

    # ---- 정상 눈 위치 a0: 집단마다 다른가
    df = df.copy()
    df["a_mean"] = (pd.to_numeric(df["OD_iris_a_temporal_mm"], errors="coerce")
                    + pd.to_numeric(df["OS_iris_a_temporal_mm"], errors="coerce")) / 2
    rng = np.random.default_rng(SEED)

    def a0_row(name, mask):
        x = df.loc[mask, ["a_mean", "age"]].dropna(subset=["a_mean"])
        s = x["a_mean"].to_numpy()
        if len(s) < 3:
            return f"| {name} | {len(s)} | - | - | - | - |"
        bs = np.median(rng.choice(s, (2000, len(s))), 1)
        med = float(np.median(s))
        K2 = 2 * cal["limbal_pd_per_mm"]
        res = s - (cal["medial_a0_mm"] + np.array([a0_age_offset_mm(a, cal) for a in x["age"]]))
        age_txt = f"{K2 * float(np.median(res)):+.0f}Δ" if x["age"].notna().all() else "(나이 없음)"
        return (f"| {name} | {len(s)} | {med:.2f} | {np.percentile(bs, 2.5):.2f}–{np.percentile(bs, 97.5):.2f} | "
                f"{K2 * (med - cal['medial_a0_mm']):+.0f}Δ | {age_txt} |")
    ok = df["dev_ok"] == 1
    L += ["## 4. 정상 눈의 홍채 위치 a0 (홍채 중심이 내안각에서 귀쪽 mm, 양안 평균) ― 집단별 중앙값", "",
          f"우리 보정값 a0 = {cal['medial_a0_mm']} mm ({cal.get('a0_ref_age')}세 기준, 임상 정렬 사진 9–15세). "
          "S 치우침 = 이 집단을 우리 보정으로 재면 S 가 치우치는 양: 고정 a0 기준 / 나이별 a0 기준(README §13.2). "
          "나이별 열이 나이대끼리 비슷하면 나이 곡선이 그 집단의 나이 변화를 설명한다는 뜻이다(절대값 차이는 촬영 조건 차이).",
          "AAF 는 저해상도(홍채 반경 중앙값 약 8px)라 사진마다 흔들림이 크지만, 중앙값은 수백 장이라 안정적이다.", "",
          "| 집단 | n | a0 중앙값 (mm) | 95% 구간 | S 치우침 (고정 a0) | S 치우침 (나이별 a0) |", "|---|---|---|---|---|---|"]
    L.append(a0_row("임상 정상(03·09·10)", ok & (df["dataset"] == "clinical") & (df["truth4"] == "NORMAL")))
    for lo, hi_ in ((2, 4), (5, 8), (9, 12)):
        L.append(a0_row(f"AAF {lo}–{hi_}세", ok & (df["dataset"] == "aaf_kids") & df["age"].between(lo, hi_)))
    L.append(a0_row("AAF 성인 18–50세", ok & (df["dataset"] == "aaf_adults")))
    for lab in ("NORMAL", "ESO", "EXO"):
        L.append(a0_row(f"Kaggle {lab} (인종 혼합, 주로 비동아시아)", ok & (df["dataset"] == "kaggle") & (df["label"] == lab)))
    L.append("")
    L += ["## 5. 속도·규모", "",
          f"- ResNet-18 미세조정: 겹당 학습 {info['t_ft_train_fold_s']}s, 추론 {1000 * info['t_ft_infer_s']:.0f} ms/장 (눈 띠 크롭 필요)",
          f"- ResNet-50+선형: 추론 {1000 * info['t_probe_infer_s']:.0f} ms/장",
          "- 비학습: 라벨(SAM ViT-B) 1–3 s/장 + 측정 0.04 s/장", ""]
    (OUT_DIR / "summary.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
