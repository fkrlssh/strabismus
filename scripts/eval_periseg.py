"""분할기별 자동 라벨 정확도: 검수 라벨(data/labelme) 대비 홍채 중심·반경, 내안각 오차.

  python scripts/eval_periseg.py label --seg periseg --images orig --out runs/periseg/fold_orig
  python scripts/eval_periseg.py label --seg periseg --ps-ckpt "periseg_synth_fold{fold}_s{seed}.pth" --ps-seeds 0 1 2 --ps-tta --ps-limbus --out ...
  python scripts/eval_periseg.py label --seg init --images zip700 --zip-dir runs/zip700/dataset --out runs/periseg/init_zip700
  python scripts/eval_periseg.py compare runs/periseg/fold_orig runs/zip700/labelme ...

--seg periseg : 사진마다 그 환자를 학습에서 뺀 fold 모델 (--ps-* 옵션, periseg.add_cli)
--seg init    : 파인튜닝 전 Periorbital 원본(models/periseg_init_combine.pth)
--seg sam     : 기존 SAM ViT-H
오차는 mm 로 환산(홍채 지름 = HVID 11.7mm). 1mm 홍채 이동 ≈ 9.3Δ (deviation.py K).
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from auto_label import SAM_CKPT, FaceDetector, SamSegmenter, label_image, load_manual_flags  # noqa: E402
from common import CSV_DIR, HVID_MM, IMG_DIR, LABELME_DIR, MODEL_PATH, ROOT, imread, save_json  # noqa: E402
import periseg  # noqa: E402


def zip_paths(zip_dir):
    return {Path(p).stem: Path(p) for p in glob.glob(f"{zip_dir}/*/*.png")}


def cmd_label(args):
    lab = pd.read_csv(CSV_DIR / "labels.csv", dtype={"patient_id": str})
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    det, manual = FaceDetector(MODEL_PATH), load_manual_flags()
    zp = zip_paths(args.zip_dir) if args.images == "zip700" else {}
    cache = {}

    def seg_for(fold):
        key = fold if args.seg == "periseg" else args.seg
        if key not in cache:
            cache[key] = (periseg.from_cli(args, fold, ROOT) if args.seg == "periseg" else SamSegmenter(SAM_CKPT)
                          if args.seg == "sam" else periseg.PeriSegmenter(ROOT / "models" / "periseg_init_combine.pth"))
        return cache[key]

    for r in lab.itertuples():
        img = imread(zp[r.image_id] if zp else IMG_DIR / f"{r.image_id}.jpg")
        js, _ = label_image(img, det, seg_for(r.fold), r.image_id, manual.get(r.image_id, {}), verbose=False)
        save_json(out / f"{r.image_id}.json", js)
        print(r.image_id, flush=True)


def shapes(path):
    js = json.load(open(path, encoding="utf-8"))
    return {s["label"]: s for s in js["shapes"]}, js


def cmd_compare(args):
    zp = zip_paths(args.zip_dir) if args.zip_dir else {}
    rows = []
    for gt_path in sorted(LABELME_DIR.glob("*.json")):
        iid = gt_path.stem
        G, gj = shapes(gt_path)
        for d in args.dirs:
            p = Path(d) / f"{iid}.json"
            if not p.exists():
                continue
            P, pj = shapes(p)
            s = pj["imageWidth"] / gj["imageWidth"]          # 저해상도 판이면 라벨을 그 해상도로 축소해 비교
            for eye in ("OD", "OS"):
                rev = gj.get("ai_review", {}).get(eye, {})
                if rev.get("unreadable") or f"iris_{eye}" not in G:
                    continue
                (gx, gy), (gex, _) = np.array(G[f"iris_{eye}"]["points"]) * s
                gr = abs(gex - gx)
                mm = HVID_MM / (2 * gr)                       # px → mm
                row = dict(dir=Path(d).name, image_id=iid, eye=eye, iris_r_px=gr)
                if f"iris_{eye}" in P:
                    (px, py), (pex, _) = np.array(P[f"iris_{eye}"]["points"])
                    row.update(iris_c_err_mm=np.hypot(px - gx, py - gy) * mm, iris_x_err_mm=(px - gx) * mm,
                               iris_r_err_pct=100 * (abs(pex - px) / gr - 1))
                if f"medial_canthus_{eye}" in P and f"medial_canthus_{eye}" in G:
                    gm = np.array(G[f"medial_canthus_{eye}"]["points"][0]) * s
                    pm = np.array(P[f"medial_canthus_{eye}"]["points"][0])
                    row.update(medial_err_mm=np.hypot(*(pm - gm)) * mm, medial_x_err_mm=(pm - gm)[0] * mm)
                rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(args.csv, index=False, encoding="utf-8-sig")

    def summ(g):
        out = {"eyes": len(g)}
        for c in ("iris_c_err_mm", "medial_err_mm"):
            v = g[c].dropna()
            out[f"{c}_med"] = v.median()
            out[f"{c}_p90"] = v.quantile(0.9)
            out[f"{c}_max"] = v.max()
            out[f"{c}_gt1mm"] = int((v > 1.0).sum())
        out["missing_iris"] = int(g["iris_c_err_mm"].isna().sum())
        # 수평 편위에 들어가는 성분: (홍채 x − 내안각 x) 의 오차 → Δ (K=9.3)
        hx = (g["iris_x_err_mm"] - g["medial_x_err_mm"]).abs().dropna()
        out["h_err_pd_med"] = 9.3 * hx.median()
        out["h_err_pd_p90"] = 9.3 * hx.quantile(0.9)
        return pd.Series(out)

    print(df.groupby("dir").apply(summ).round(2).to_string())


def cmd_phantom(args):
    """팬텀 결과(phantom.csv) → 채택 기준 지표 (자동 라벨 경로, mixture 규칙).
    설계 = 고정 모드 수평 156건, 검증 = 무작위 모드 수평 156건 (README §16.2)."""
    out = []
    for d in args.dirs:
        df = pd.read_csv(Path(d) / "phantom.csv")
        df = df[(df.path == "synth") & (df.rule == "mixture")]
        ok = df.h_type == df.true_h_type
        row = {"run": Path(d).name}
        for mode in ("fixed", "random"):
            m = (df["mode"] == mode) & (df.axis == "h")
            row[f"{mode}_h"] = f"{int(ok[m].sum())}/{int(m.sum())}"
            for a in (12, 20, 30):
                ma = m & (df.dpd.abs() == a)
                row[f"{mode}_{a}"] = int(ok[ma].sum())
            # 수직: phantom_check.write_summary §5 와 같게 ±20·30Δ, 판정 가능, 방향과 위로 간 눈(V 부호)까지 맞아야 정답
            mv = (df["mode"] == mode) & (df.axis == "v") & (df.dpd.abs() >= 20)
            dec = mv & df.v_type.isin(["hyper", "hypo"])
            hit = dec & (df.v_type == df.true_v_dir) & (np.sign(df.V) == np.sign(df.true_v))
            row[f"{mode}_v_dir"] = f"{int(hit.sum())}/{int(dec.sum())} (판정 {int(dec.sum())}/{int(mv.sum())})"
        b = df["mode"] == "base"
        row["base_spec"] = f"{int(ok[b].sum())}/{int(b.sum())}"
        v = df["mode"] == "version"
        row["version_normal"] = f"{int(ok[v].sum())}/{int(v.sum())}"
        out.append(row)
    print(pd.DataFrame(out).set_index("run").to_string())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("label")
    a.add_argument("--seg", choices=["periseg", "init", "sam"], required=True)
    periseg.add_cli(a)
    a.add_argument("--images", choices=["orig", "zip700"], default="orig")
    a.add_argument("--zip-dir", default=str(ROOT / "runs" / "zip700" / "dataset"))
    a.add_argument("--out", required=True)
    b = sub.add_parser("compare")
    b.add_argument("dirs", nargs="+")
    b.add_argument("--zip-dir", default=None)
    b.add_argument("--csv", default=str(ROOT / "runs" / "periseg" / "compare.csv"))
    c = sub.add_parser("phantom")
    c.add_argument("dirs", nargs="+", help="outputs/phantom_check* 폴더")
    args = ap.parse_args()
    {"label": cmd_label, "compare": cmd_compare, "phantom": cmd_phantom}[args.cmd](args)


if __name__ == "__main__":
    main()
