"""합성 편위 검증(디지털 팬텀): 정렬된 사진에서 한 눈을 알려진 Δ 만큼 '돌려' 만든 사진을 같은 경로로 다시 잰다.

새 데이터 없이 측정 전 과정(자동 라벨 → 기하·반사 → 가설 결합 → 판정)이 편위 크기·방향·편위안을 얼마나 맞게 읽는지,
특히 실제 사례가 없는 상·하사시를 확인한다. 사람 간 해부학 차이는 바탕 사진(정렬 상태를 아는 4명)의 것이 그대로 들어간다.

눈 돌림 모형 (회전 중심 기준). 합성 물리는 측정 모형과 따로 둔다('역 범죄' 방지).
  홍채(각막윤부) 중심 이동  = L_i · sinθ   고정 모드 L_i = 10 mm (K 10Δ/mm 상당)
  각막 반사(먼 광원) 이동  = L_c · sinθ,  L_c = L_i − 100 / HR   고정 모드 HR = 21Δ/mm → 5.24 mm
                             (반사는 각막 곡률중심과 같이 움직임)
  측정 모형은 K 9.3 / HR 19.9 (동아시아 소아 문헌 중앙, deviation.py) → 고정 모드도 상수가 7% 어긋난 조건이다.
  무작위 모드는 HR ~ N(19.3, 1.8), L_i ~ N(10, 0.7) 에서 합성마다 새로 뽑는다.
  θ = atan(Δ/100).  눈꺼풀·내안각은 그대로 두고, 안검열 안의 안구(공막+홍채)만 움직인다.
  안구가 눈꺼풀 밑에서 새로 드러나는 부분은 안검열 안쪽 내용을 바깥으로 이어 그린 값(inpaint)으로 채운다.
  내안각 주변 0.8–2.0 mm 는 이동을 0 → 1 로 서서히 키워 누점·눈물언덕이 끌려가지 않게 한다.
  각막 반사는 홍채 안 '배경(2mm 중앙값)보다 밝은 성분 전체'를 한 층으로 떼어 반사 이동량만큼 따로 옮긴다.
  홍채의 원근 축소(cosθ, 30Δ 에서 4%)는 넣지 않았다.

평가
  synth  : 합성 사진을 빠른 경로(SAM ViT-B)로 다시 라벨 → 측정 (실제 운용과 같은 경로)
  oracle : 원래 라벨(ViT-H)의 홍채·동공 원만 같은 만큼 옮기고 합성 사진으로 측정 (분할 오차를 뺀 측정 모형 자체의 반응)
  보정은 바탕 사진의 환자를 뺀 보정(LOPO), 환자 편향 보정 없음 (= 새 사람 조건).

    python scripts/phantom_check.py            # 합성 + 라벨(캐시) + 측정
    python scripts/phantom_check.py --summary  # 측정·요약만 다시
산출: outputs/phantom_check/phantom.csv, summary.md, examples/*.jpg
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CSV_DIR, IMG_DIR, LABELME_DIR, ROOT, SIDES, imread, imwrite, load_json, parse_labelme, save_json  # noqa: E402
import deviation as dv  # noqa: E402

OUT_DIR = ROOT / "outputs" / "phantom_check"
# 바탕 사진: 정렬 상태를 아는 사진 (03 회복, 09·10 사위 = 0Δ, 01 은 반사법 성공 사진 = 그 순간 R)
BASE_PICK = {"01": 4, "03": 2, "09": 3, "10": 4}
# 수평 판정 규칙 (deviation.py h_decision): 이전 혼합 평균 / 베이즈 P≥0.5 / 베이즈 P≥0.32 (잡음 모델에서 특이도 90% 가 되는 경계)
RULES = {"mixture": {"h_decision": "mixture"}, "bayes": {"h_decision": "bayes", "strab_p_cut": 0.5},
         "bayes90": {"h_decision": "bayes", "strab_p_cut": 0.32}}
GRID = [("h", d) for d in (-30, -20, -12, 12, 20, 30)] + [("v", d) for d in (-30, -20, -12, 12, 20, 30)]
# 시선 이동(두 눈이 같은 쪽으로) ― 사시가 아니므로 정상범위가 나와야 한다. h: +면 두 눈이 영상 왼쪽(OD 귀쪽·OS 코쪽)
VGRID = [("h", -20), ("h", 20), ("v", -20), ("v", 20)]
# '역 범죄' 방지: 합성에 쓰는 물리 상수를 측정 모형(K=10, HR=21)과 다르게 문헌 분포에서 뽑는다
#   HR ~ N(19.3, 1.8) Δ/mm (Pundlik 2019 TVST, 성인 25명 사진 Hirschberg), 회전중심–홍채면 L_i ~ N(10.0, 0.7) mm
GEN_HR, GEN_LI = (19.3, 1.8), (10.0, 0.7)
# 고정 모드의 합성 물리 (캐시 라벨과 맞춰 둠 = 이전 측정 상수)
GEN_FIXED_LI, GEN_FIXED_HR = 10.0, 21.0


def gen_physics(key: str):
    import zlib
    rng = np.random.default_rng(zlib.crc32(key.encode()))
    hr = float(np.clip(rng.normal(*GEN_HR), 15.0, 25.0))
    li = float(np.clip(rng.normal(*GEN_LI), 8.5, 11.5))
    return li, li - 100.0 / hr, hr


# ============================================================ 합성
def _odd(k):
    k = int(round(k))
    return max(3, k + (k + 1) % 2)


def synth_rotation(img, js, side, axis, dpd, cal, L_i=None, L_c=None,
                   inpaint=cv2.INPAINT_TELEA, er_mm=0.5, ramp=(0.8, 2.0), return_warp=False):
    """side 눈을 axis('h' 수평: +귀쪽=외편위 / 'v' 수직: +위) 방향으로 dpd Δ 돌린 사진과 이동 벡터(px).
    L_i, L_c(mm) 를 주면 그 물리 상수로 합성(무작위 물리 모드), 아니면 고정 모드 값(GEN_FIXED_*).
    inpaint·er_mm·ramp 는 학습용 합성(synth_bank.py)에서만 바꾼다(팬텀 생성 방식을 그대로 외우지 않게).
    return_warp=True 면 (x0, y0, mx, my, blend) 도 돌려준다: 같은 변형으로 학습 target 을 만들기 위함."""
    E = parse_labelme(js)["eyes"]
    R = dv.face_frame(E)
    ppm = dv.binocular_scale(E)
    e = E[side]
    (c, r) = e["iris"]
    poly = np.asarray(e["eye"], np.float64)
    if L_i is None:
        L_i = GEN_FIXED_LI
        L_c = L_i - 100.0 / GEN_FIXED_HR
    th = math.atan(dpd / 100.0)
    if axis == "h":
        dirv = -R[0] if side == "OD" else R[0]           # 귀쪽
    else:
        dirv = -R[1]                                      # 위
    s_i = ppm * L_i * math.sin(th) * dirv
    s_r = ppm * L_c * math.sin(th) * dirv
    # ---- 눈 주변 ROI
    pad = int(np.linalg.norm(s_i) + r + 10)
    x0, y0 = np.floor(poly.min(0)).astype(int) - pad
    x1, y1 = np.ceil(poly.max(0)).astype(int) + pad
    H, W = img.shape[:2]
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    roi = img[y0:y1, x0:x1].copy()
    off = np.array([x0, y0], float)
    P = np.round(poly - off).astype(np.int32)
    M = np.zeros(roi.shape[:2], np.uint8)
    cv2.fillPoly(M, [P], 1)
    cc = np.asarray(c, float) - off
    yy, xx = np.mgrid[:roi.shape[0], :roi.shape[1]].astype(np.float32)
    disc = (np.hypot(xx - cc[0], yy - cc[1]) <= 0.98 * r) & (M > 0)
    # ---- 1) 각막 반사 층 분리: 반사 = 홍채 안에서 2mm 중앙값 배경보다 밝은 부분 전체(문턱 없음, 세 채널 같게).
    #         문턱(>18)으로 밝은 핵만 떼면 반사의 무리(halo)가 홍채와 같이 움직여 반사 이동이 절반쯤만 보인다
    #         (oracle 반사 기울기 0.52 → 이 방식 0.84, scratchpad 시험).
    V = roi.max(axis=2)
    bg = cv2.medianBlur(V, _odd(2.0 * ppm))
    hl = np.clip(V.astype(np.float32) - bg.astype(np.float32), 0, None) * disc
    base = np.clip(roi.astype(np.float32) - hl[..., None], 0, 255).astype(np.uint8)
    delta = np.repeat(hl[..., None], 3, axis=2)
    # ---- 2) 안구 바깥으로 이어 그리기. 안검열 다각형 가장자리는 눈꺼풀 테두리·속눈썹이 섞여 있으므로
    #         0.5mm 안쪽(M_in)만 '안구'로 보고, 그 바깥 테두리 띠는 움직이지 않는 눈꺼풀로 둔다.
    er = max(3, int(round(er_mm * ppm)))
    M_in = cv2.erode(M, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * er + 1, 2 * er + 1)))
    globe = cv2.inpaint(base, (1 - M_in).astype(np.uint8), 5, inpaint)
    M = M_in
    # ---- 3) 이동장: 내안각 근처는 0 → 1
    med, _ = dv._canthi(e, side)
    dmed = np.hypot(xx - (med[0] - off[0]), yy - (med[1] - off[1])) / ppm
    phi = np.clip((dmed - ramp[0]) / (ramp[1] - ramp[0]), 0, 1).astype(np.float32)
    mx, my = (xx - phi * s_i[0]).astype(np.float32), (yy - phi * s_i[1]).astype(np.float32)
    moved = cv2.remap(globe, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    rx, ry = (xx - s_r[0]).astype(np.float32), (yy - s_r[1]).astype(np.float32)
    dsh = cv2.remap(delta, rx, ry, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    new_disc = (np.hypot(xx - cc[0] - s_i[0], yy - cc[1] - s_i[1]) <= 0.98 * r).astype(np.float32)
    comp = np.clip(moved.astype(np.float32) + dsh * new_disc[..., None], 0, 255)
    ms = cv2.GaussianBlur(M.astype(np.float32), (5, 5), 0)[..., None]
    out_roi = ms * comp + (1 - ms) * roi.astype(np.float32)
    out = img.copy()
    out[y0:y1, x0:x1] = np.clip(out_roi, 0, 255).astype(np.uint8)
    if return_warp:
        return out, s_i, s_r, (x0, y0, mx, my, ms[..., 0])
    return out, s_i, s_r


def shift_labels(js, side, s_i, s_r):
    """oracle 라벨: 해당 눈의 홍채·동공 원 중심을 s_i, 반사 다각형을 s_r 만큼 옮긴다 (안검열·안각은 그대로)."""
    j = copy.deepcopy(js)
    for sh in j.get("shapes", []):
        part, _, sd = sh["label"].rpartition("_")
        if sd != side:
            continue
        if part in ("iris", "pupil"):
            sh["points"] = [[x + s_i[0], y + s_i[1]] for x, y in sh["points"]]
        elif part in ("reflex", "glint"):
            sh["points"] = [[x + s_r[0], y + s_r[1]] for x, y in sh["points"]]
    return j


# ============================================================ 정답
def truth_of(axis, dpd, side, base_h):
    if axis == "h":
        H = base_h + dpd
        return dict(true_h=H, true_v=0.0, true_h_type="ortho" if abs(H) < 10 else ("exo" if H > 0 else "eso"),
                    true_v_dir="", true_eye=side)
    v = dpd if side == "OD" else -dpd                     # + 우안이 위
    return dict(true_h=base_h, true_v=float(v), true_h_type="ortho" if abs(base_h) < 10 else ("exo" if base_h > 0 else "eso"),
                true_v_dir=("hyper" if dpd > 0 else "hypo"), true_eye=side)


def pick_bases(raw):
    rows = []
    for pid, k in BASE_PICK.items():
        d = raw[(raw["patient_id"] == pid) & (raw["dev_ok"] == 1)]
        if pid == "01":
            d = d[d["reg_ok"] == 1]
        d = d.sort_values("image_id")
        idx = np.unique(np.linspace(0, len(d) - 1, min(k, len(d))).round().astype(int))
        rows.append(d.iloc[idx])
    return pd.concat(rows)


# ============================================================ 실행
def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--seg", choices=["sam", "periseg"], default="sam",
                    help="빠른 자동 라벨의 분할기. periseg = 바탕 환자를 학습에서 뺀 fold 모델(--ps-ckpt 의 {fold})")
    ap.add_argument("--out-name", default=None, help="결과 폴더 outputs/<이름> (기본: phantom_check / phantom_check_periseg)")
    import periseg
    periseg.add_cli(ap)
    args = ap.parse_args()
    global OUT_DIR
    if args.out_name or args.seg == "periseg":
        OUT_DIR = ROOT / "outputs" / (args.out_name or "phantom_check_periseg")
    if args.seg == "periseg" and "{fold}" not in args.ps_ckpt:
        ap.error("팬텀은 바탕 환자를 학습에서 뺀 fold 모델만 씀: --ps-ckpt 에 {fold} 필요")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # 자동 라벨 캐시(OUT_DIR/labels)는 분할기 설정이 같을 때만 재사용
    cfg = {"seg": args.seg, **(periseg.cli_config(args) if args.seg == "periseg" else {})}
    cfg_path = OUT_DIR / "config.json"
    if cfg_path.exists() and load_json(cfg_path) != cfg:
        ap.error(f"{OUT_DIR} 에 다른 설정의 라벨 캐시가 있음 ({load_json(cfg_path)}) → --out-name 으로 새 폴더 지정")
    save_json(cfg_path, cfg)
    base_cal = json.loads(json.dumps(dv.DEFAULT_CAL))
    raw = dv.raw_all(base_cal)
    cals = {pid: dv.calibrate(raw[raw["patient_id"] != pid], base_cal, verbose_notes=False) for pid in BASE_PICK}
    bases = pick_bases(raw)
    print("바탕 사진", len(bases), bases.groupby("patient_id").size().to_dict())
    det = sam = None
    if not args.summary:
        from auto_label import MODEL_PATH, SAM_FAST_CKPT, FaceDetector, SamSegmenter
        det = FaceDetector(MODEL_PATH)
        if args.seg == "sam":
            sam = SamSegmenter(SAM_FAST_CKPT)
        else:
            fold = pd.read_csv(CSV_DIR / "labels.csv", dtype={"patient_id": str}).groupby("patient_id").fold.first()
            segs = {}
    rows = []
    for b in bases.itertuples():
        cal = cals[b.patient_id]
        if det is not None and args.seg == "periseg":
            k = int(fold[b.patient_id])
            if k not in segs:
                segs[k] = periseg.from_cli(args, k, ROOT)
            sam = segs[k]
        img = imread(IMG_DIR / f"{b.image_id}.jpg")
        js = load_json(LABELME_DIR / f"{b.image_id}.json")
        flags = {"glasses": bool(b.glasses), "trial_frame": bool(b.trial_frame)}
        base_h = 0.0 if b.patient_id != "01" else float(-cal["hirschberg_pd_per_mm"] * b.reg_tx_mm - cal["reflex_h0_pd"])
        cases = ([("base", "0", None, 0)] + [("fixed", s, a, d) for s in SIDES for a, d in GRID]
                 + [("random", s, a, d) for s in SIDES for a, d in GRID] + [("version", "OU", a, d) for a, d in VGRID])
        for mode, side, axis, dpd in cases:
            tag = {"base": "base", "fixed": f"{side}_{axis}{dpd:+d}", "random": f"rnd_{side}_{axis}{dpd:+d}",
                   "version": f"ver_{axis}{dpd:+d}"}[mode]
            gen_hr = None
            if axis is None:
                sim, s_i, s_r = img, np.zeros(2), np.zeros(2)
            elif mode == "version":
                sgn = {"OD": 1, "OS": -1} if axis == "h" else {"OD": 1, "OS": 1}
                sim, shifts = img, {}
                for s in SIDES:
                    sim, a_, b_ = synth_rotation(sim, js, s, axis, sgn[s] * dpd, cal)
                    shifts[s] = (a_, b_)
            else:
                L_i = L_c = None
                if mode == "random":
                    L_i, L_c, gen_hr = gen_physics(f"{b.image_id}_{tag}")
                sim, s_i, s_r = synth_rotation(img, js, side, axis, dpd, cal, L_i, L_c)
            jp = OUT_DIR / "labels" / f"{b.image_id}_{tag}.json"
            if jp.exists():
                jfast = load_json(jp)
            elif det is not None:
                from auto_label import label_image
                jfast, _ = label_image(sim, det, sam, b.image_id, flags, verbose=False, fast_detect=True)
                save_json(jp, jfast)
            else:
                continue
            if axis is not None and dpd in (-30, 30) and b.image_id == bases.iloc[0]["image_id"]:
                imwrite(OUT_DIR / "examples" / f"{b.image_id}_{tag}.jpg", sim, [cv2.IMWRITE_JPEG_QUALITY, 92])
            if mode == "version":
                joracle = js
                for s in SIDES:
                    joracle = shift_labels(joracle, s, *shifts[s])
                tr = truth_of("h", 0, "", base_h)
            else:
                joracle = shift_labels(js, side, s_i, s_r) if axis is not None else js
                tr = truth_of(axis or "h", dpd, side if axis else "", base_h)
            for path, jj in (("synth", jfast), ("oracle", joracle)):
              rawm = {**dv.raw_measure(jj, sim, cal), "age": getattr(b, "age", None)}
              for rule, extra in RULES.items():
                o = dv.finalize(rawm, {**cal, **extra})
                rows.append(dict(image_id=b.image_id, patient_id=b.patient_id, mode=mode, gen_hr=gen_hr, path=path, rule=rule,
                                 side=side, axis=axis or "-",
                                 dpd=dpd, base_h=round(base_h, 1), **tr, dev_ok=o.get("dev_ok"),
                                 H=o.get("dev_h_pd"), H_sigma=o.get("dev_h_sigma_pd"), h_type=o.get("dev_h_type"),
                                 h_eye=o.get("dev_h_eye"), p_od=o.get("dev_h_p_od"), conf=o.get("dev_h_conf"),
                                 V=o.get("dev_v_pd"), v_type=o.get("dev_v_type"), v_eye=o.get("dev_v_eye"),
                                 reg_ok=o.get("reg_ok"), R=o.get("dev_h_reflex_pd"), S=o.get("dev_h_canthal_pd"),
                                 D=o.get("dev_h_asym_pd"), Vc=o.get("dev_v_canthal_pd"), Vr=o.get("dev_v_reflex_pd"),
                                 p_strab=o.get("dev_h_p_strab")))
        print(f"  {b.image_id} 완료 ({len(rows)}행)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "phantom.csv", index=False, encoding="utf-8-sig")
    write_summary(df)


def _ci(k, n):
    """Wilson 95% 구간."""
    if n == 0:
        return "–"
    z, p = 1.96, k / n
    den = 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / den, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return f"{100 * max(0, mid - half):.0f}–{100 * min(1, mid + half):.0f}%"


def write_summary(df):
    L = ["## 합성 편위 검증 (디지털 팬텀)", "",
         f"바탕 사진 {df['image_id'].nunique()}장 / {df['patient_id'].nunique()}명 (정렬 상태를 앎). "
         "한 눈을 알려진 Δ 만큼 돌린 합성 사진을 잰다. 반응(직선성)은 같은 바탕 사진의 측정값을 빼서 본다(해부학 편향 상쇄).", ""]
    if "mode" not in df.columns:
        df = df.assign(mode=np.where(df["axis"] == "-", "base", "fixed"))
    allok = df[df["dev_ok"] == 1].copy()
    ok = allok[allok["mode"].isin(["base", "fixed"])]
    df_fx = df[df["mode"].isin(["base", "fixed"])]
    mix = ok[ok["rule"] == "mixture"]
    base = mix[mix["axis"] == "-"].set_index(["image_id", "path"])
    syn = mix[mix["axis"] != "-"].copy()
    for col in ("H", "V", "R"):
        syn[f"{col}_base"] = [base[col].get((i, p), np.nan) for i, p in zip(syn["image_id"], syn["path"])]
    syn["dH"], syn["dV"], syn["dR"] = syn["H"] - syn["H_base"], syn["V"] - syn["V_base"], syn["R"] - syn["R_base"]
    syn["applied_v"] = np.where(syn["side"] == "OD", syn["dpd"], -syn["dpd"])
    allsyn = df_fx[(df_fx["axis"] != "-") & (df_fx["rule"] == "mixture")]
    L += [f"합성 {len(allsyn) // 2}장 × 2 경로. 측정 실패(얼굴·눈 검출) synth {int((allsyn[allsyn.path == 'synth']['dev_ok'] != 1).sum())}장.", ""]
    L += ["### 1. 반응 직선성 (측정 변화 = 기울기 × 넣은 편위 + 절편, 혼합 추정값)", "",
          "| 경로 | 축 | n | 기울기 | 절편 | 잔차 SD | 반사 성공 시 반사 기울기 (n) |", "|---|---|---|---|---|---|---|"]
    for path in ("oracle", "synth"):
        for axis, ycol, xcol in (("h", "dH", "dpd"), ("v", "dV", "applied_v")):
            s = syn[(syn["path"] == path) & (syn["axis"] == axis)].dropna(subset=[ycol])
            if axis == "v":
                s = s[s["v_type"] != "undetermined"]
            if len(s) < 3:
                continue
            k, b0 = np.polyfit(s[xcol], s[ycol], 1)
            res = s[ycol] - (k * s[xcol] + b0)
            rr = s.dropna(subset=["dR"]) if axis == "h" else s.iloc[0:0]
            rtxt = f"{np.polyfit(rr['dpd'], rr['dR'], 1)[0]:.2f} ({len(rr)})" if len(rr) >= 3 else "–"
            L.append(f"| {path} | {'수평' if axis == 'h' else '수직(판정 가능)'} | {len(s)} | {k:.2f} | {b0:+.1f}Δ | {res.std(ddof=2):.1f}Δ | {rtxt} |")
    L += ["", "oracle = 분할 오차 없이 측정 모형만의 반응, synth = 실제 운용 경로(빠른 자동 라벨). "
          "기울기 기대값: 합성 물리(L_i 10mm, HR 21)와 측정 상수(K 9.3, HR 19.9)의 비 ≈ 0.93–0.95, sinθ 때문에 30Δ 에서 조금 더 작다.", ""]
    # ---- 수평 판정: 규칙별
    rules = [r for r in RULES if r in set(ok["rule"])]
    L += ["### 2. 수평 판정 (새 사람 조건) ― 규칙별 '유형(내/외) 일치 / 그중 편위안 맞음'", "",
          "| 경로 | 넣은 편위 | n | " + " | ".join(rules) + " |", "|---|---|---|" + "---|" * len(rules)]
    for path in ("synth", "oracle"):
        for d in [0] + sorted(x for x in ok["dpd"].unique() if x != 0):
            cells, n = [], 0
            for rule in rules:
                if d == 0:
                    s = ok[(ok["rule"] == rule) & (ok["path"] == path) & (ok["axis"] == "-")]
                    k = int((s["h_type"] == s["true_h_type"]).sum())
                    cells.append(f"{k}/{len(s)} (정상범위)")
                else:
                    s = ok[(ok["rule"] == rule) & (ok["path"] == path) & (ok["axis"] == "h") & (ok["dpd"] == d)]
                    hit = s["h_type"] == s["true_h_type"]
                    eye = int((s.loc[hit, "h_eye"] == s.loc[hit, "true_eye"]).sum())
                    cells.append(f"{int(hit.sum())}/{len(s)} ({100 * hit.mean():.0f}%, 눈 {eye})")
                n = len(s)
            L.append(f"| {path} | {'0Δ(바탕)' if d == 0 else f'{d:+d}Δ'} | {n} | " + " | ".join(cells) + " |")
    L += ["", "| 경로 | 규칙 | 특이도(바탕) | 95% 구간 | 민감도 ±12Δ | ±20Δ | ±30Δ | 수직 합성 사진의 수평 위양성 |", "|---|---|---|---|---|---|---|---|"]
    for path in ("synth", "oracle"):
        for rule in rules:
            s = ok[(ok["rule"] == rule) & (ok["path"] == path)]
            b_ = s[s["axis"] == "-"]
            sp = int((b_["h_type"] == "ortho").sum())
            se = []
            for d in (12, 20, 30):
                q = s[(s["axis"] == "h") & (s["dpd"].abs() == d)]
                se.append(f"{100 * (q['h_type'] == q['true_h_type']).mean():.0f}%")
            vv = s[s["axis"] == "v"]
            L.append(f"| {path} | {rule} | {sp}/{len(b_)} | {_ci(sp, len(b_))} | " + " | ".join(se)
                     + f" | {int((vv['h_type'] != vv['true_h_type']).sum())}/{len(vv)} |")
    # ---- 수직 (규칙 무관)
    L += ["", "### 3. 수직 판정 (실제 사례가 없던 상·하사시)", "",
          "| 경로 | 넣은 편위(위+) | n | 판정 가능 | 상/하·방향 일치(판정 가능 중) | 95% 구간 | 편위안 맞음 |", "|---|---|---|---|---|---|---|"]
    vm = ok[(ok["rule"] == "mixture") & (ok["axis"] == "v")]
    for path in ("synth", "oracle"):
        for d in sorted(vm["dpd"].unique()):
            s = vm[(vm["path"] == path) & (vm["dpd"] == d)]
            det_ = s[s["v_type"] != "undetermined"]
            hit = (det_["v_type"] == det_["true_v_dir"]) & (np.sign(det_["V"]) == np.sign(det_["true_v"]))
            eye = int((det_.loc[hit, "v_eye"] == det_.loc[hit, "true_eye"]).sum())
            L.append(f"| {path} | {d:+d}Δ | {len(s)} | {len(det_)} | {int(hit.sum())}/{len(det_)} | {_ci(int(hit.sum()), len(det_))} | {eye}/{int(hit.sum())} |")
    L += ["", f"수직 정상범위 경계는 보정값(약 {dv.load_cal()['normal_v_pd']:g}Δ, 환자를 뺀 보정마다 조금 다름)이라 ±12Δ 는 "
          "'정상범위'로 나오는 것이 설계대로다. 판정 가능 = 두 눈의 위·아래 각막윤부가 보임.", ""]
    # ---- 크기 오차
    L += ["### 4. 크기 오차 (|넣은 편위| ≥ 20Δ, 측정 − 정답, 혼합 추정값)", "", "| 경로 | 축 | n | 평균 오차 | MAE | 95% LoA |", "|---|---|---|---|---|---|"]
    for path in ("synth", "oracle"):
        for axis, mcol, tcol in (("h", "H", "true_h"), ("v", "V", "true_v")):
            s = mix[(mix["path"] == path) & (mix["axis"] == axis) & (mix["dpd"].abs() >= 20)].dropna(subset=[mcol])
            if axis == "v":
                s = s[s["v_type"] != "undetermined"]
            if len(s) < 3:
                continue
            e = s[mcol] - s[tcol]
            L.append(f"| {path} | {'수평' if axis == 'h' else '수직'} | {len(s)} | {e.mean():+.1f}Δ | {e.abs().mean():.1f}Δ | "
                     f"{e.mean() - 1.96 * e.std():+.1f} ~ {e.mean() + 1.96 * e.std():+.1f}Δ |")
    # ---- 5. 무작위 물리 (역 범죄 방지)
    rnd = allok[allok["mode"] == "random"]
    if len(rnd):
        L += ["", "### 5. 합성 물리 상수를 측정 모형과 다르게 뽑았을 때 (HR ~ N(19.3, 1.8), L_i ~ N(10, 0.7) mm)", "",
              f"측정 상수는 그대로 K = {dv.DEFAULT_CAL['limbal_pd_per_mm']}Δ/mm, HR = {dv.DEFAULT_CAL['hirschberg_pd_per_mm']}Δ/mm. "
              "같은 모형으로 만들고 같은 모형으로 푸는 '역 범죄'를 피하기 위한 검사.", "",
              "| 경로 | 규칙 | 수평 기울기(혼합) | 민감도 ±12Δ | ±20Δ | ±30Δ | 수직 방향 일치(±20·30Δ, 판정 가능 중) |", "|---|---|---|---|---|---|---|"]
        rb = allok[(allok["mode"] == "base")].set_index(["image_id", "path", "rule"])["H"]
        for path in ("synth", "oracle"):
            for rule in rules:
                s = rnd[(rnd["path"] == path) & (rnd["rule"] == rule)]
                h = s[s["axis"] == "h"].copy()
                h["dH"] = h["H"] - [rb.get((i, path, "mixture"), np.nan) for i in h["image_id"]]
                hh = h.dropna(subset=["dH"])
                slope = f"{np.polyfit(hh['dpd'], hh['dH'], 1)[0]:.2f}" if rule == "mixture" and len(hh) > 3 else "–"
                se = [f"{100 * (q['h_type'] == q['true_h_type']).mean():.0f}%" for d in (12, 20, 30)
                      for q in [h[h["dpd"].abs() == d]]]
                v = s[(s["axis"] == "v") & (s["dpd"].abs() >= 20) & (s["v_type"] != "undetermined")]
                vh = int(((v["v_type"] == v["true_v_dir"]) & (np.sign(v["V"]) == np.sign(v["true_v"]))).sum())
                L.append(f"| {path} | {rule} | {slope} | " + " | ".join(se) + f" | {vh}/{len(v)} |")
    # ---- 6. 시선 이동 불변성
    ver = allok[allok["mode"] == "version"]
    if len(ver):
        L += ["", "### 6. 시선 이동 불변성 (두 눈을 같은 쪽으로 20Δ ― 사시 아님)", "",
              "| 경로 | 규칙 | 수평 20Δ 시선: 정상범위 | 수직 20Δ 시선: 수평 정상범위 / 수직 정상·보류 | 수평 시선 때 반사 성공 / 반사값 중앙값 |", "|---|---|---|---|---|"]
        for path in ("synth", "oracle"):
            for rule in rules:
                s = ver[(ver["path"] == path) & (ver["rule"] == rule)]
                h, v = s[s["axis"] == "h"], s[s["axis"] == "v"]
                rr = h[h["reg_ok"] == 1]
                L.append(f"| {path} | {rule} | {int((h['h_type'] == 'ortho').sum())}/{len(h)} | "
                         f"{int((v['h_type'] == 'ortho').sum())}/{len(v)} / {int(v['v_type'].isin(['ortho', 'undetermined']).sum())}/{len(v)} | "
                         f"{len(rr)}/{len(h)} / {rr['R'].median() if len(rr) else float('nan'):+.1f}Δ |")
        L += ["", "반사법은 두 눈의 반사 패턴을 비교하므로 시선 이동에 영향을 받지 않아야 한다(두 눈이 같이 밀림). "
              "기하(S)는 두 눈 이동이 상쇄되지만 D 는 2배로 커진다 ― 카메라를 보지 않은 사진의 위험."]
    L += ["", "한계: 합성 물리는 문헌 범위 안의 한 값(고정) 또는 분포(§5)이고, 측정 상수와 다르게 두었다(README §13). "
          "눈꺼풀 모양 변화(위·아래 주시 때 눈꺼풀이 따라 움직임), 홍채 원근 축소, 실제 사시안의 해부학은 들어 있지 않다. "
          "아래쪽 합성은 위쪽에 새로 드러나는 공막을 홍채·속눈썹 색으로 이어 그려 어두운 띠가 남는다."]
    (OUT_DIR / "summary.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
