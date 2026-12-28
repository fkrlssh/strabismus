"""3차 1단계 (strabismus 환경): 빠른 자동 라벨 만들기 (README '3차').

- 실제 53장: SAM ViT-B 자동 라벨 → work/labels_sam_auto/, periseg fold 모델 자동 라벨 → work/labels_ps/
- 팬텀 377장(바탕·고정·무작위·시선 이동, work/phantom/*.png): periseg → work/labels_ps_ph/
  (SAM 팬텀 라벨은 2차와 같은 outputs/phantom_check/labels 를 그대로 쓴다)
- periseg: 사진마다 그 환자의 fold 를 학습에서 뺀 모델 periseg_synth_fold{k}_s{0,1,2}.pth 앙상블 (sylee 채택 설정).
- jongmin 홍채용 작업 목록 → work/tasks3.json (periseg 라벨의 눈구석)
이미 만든 라벨은 건너뛴다(이어 하기). 설정이 바뀌면 config 확인에서 멈춘다.

    python hybrid/sylee_label.py            # fold 모델 12개 필요
    python hybrid/sylee_label.py --smoke    # foldall 모델로 2장만, scratch 폴더에 (코드 점검용, 평가에 안 씀)
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SY = ROOT / "teammates" / "seyoung"     # 세영 코드 사본 (origin/sylee 6cca44b, git 제외)
VS = SY / "scripts"
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(HERE))
from common import CSV_DIR, IMG_DIR, LABELME_DIR, MODEL_PATH, imread, load_json, save_json  # noqa: E402
import auto_label as al  # noqa: E402
import deviation as dv  # noqa: E402
from prepare import canthi  # noqa: E402

WORK = HERE / "work"
SEEDS = (0, 1, 2)
CKPT = "periseg_synth_fold{fold}_s{seed}.pth"


def load_vendor(name, alias):
    spec = importlib.util.spec_from_file_location(alias, VS / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules[alias] = m
    spec.loader.exec_module(m)
    return m


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    ps = load_vendor("periseg", "periseg")
    al_s = load_vendor("auto_label", "auto_label_sylee")

    lab = pd.read_csv(CSV_DIR / "labels.csv", dtype={"patient_id": str})
    fold_of = lab.groupby("patient_id").fold.first().astype(int).to_dict()
    base = json.loads(json.dumps(dv.DEFAULT_CAL))
    raw_b = dv.raw_all(base).set_index("image_id")
    meta = (json.loads((WORK / "phantom_meta.json").read_text(encoding="utf-8"))
            + json.loads((WORK / "phantom_meta2.json").read_text(encoding="utf-8")))

    if args.smoke:
        out = WORK / "smoke"          # 점검용 (work/ 는 git 제외)
        folds = {"all"}
        ck = lambda k: [SY / "models" / CKPT.format(fold="all", seed=s) for s in SEEDS]  # noqa: E731
        real_ids = list(raw_b.index[:1])
        meta = meta[:1]
    else:
        out = WORK
        folds = set(fold_of.values())
        ck = lambda k: [SY / "models" / CKPT.format(fold=k, seed=s) for s in SEEDS]  # noqa: E731
        real_ids = list(raw_b.index)
    missing = [p.name for k in folds for p in ck(k) if not p.exists()]
    if missing:
        sys.exit(f"가중치 없음: {missing}")
    cfg = dict(ckpt=CKPT, seeds=list(SEEDS), tta=False, limbus=False, fast_detect=True, sylee_commit="6cca44b")
    cfg_p = out / "labels_ps_config.json"
    if cfg_p.exists() and json.loads(cfg_p.read_text(encoding="utf-8")) != cfg:
        sys.exit(f"{cfg_p} 설정이 다름 → 라벨 폴더를 지우고 다시")
    out.mkdir(parents=True, exist_ok=True)
    cfg_p.write_text(json.dumps(cfg), encoding="utf-8")

    det = al.FaceDetector(MODEL_PATH)
    sam = al.SamSegmenter(al.SAM_FAST_CKPT)
    segs = {}

    def seg(k):
        if k not in segs:
            segs[k] = ps.PeriSegmenter(ck(k))
            print(f"  periseg fold {k}: {segs[k].name}", flush=True)
        return segs[k]

    def fl(row):
        return {"glasses": bool(row.glasses), "trial_frame": bool(row.trial_frame)}

    jobs = []   # (분할기 이름, 모듈, 분할기 함수, 영상 함수, 저장 경로, 작업 키)
    for iid in real_ids:
        r = raw_b.loc[iid]
        k = "all" if args.smoke else fold_of[r.patient_id]
        img_f = lambda iid=iid: imread(IMG_DIR / f"{iid}.jpg")  # noqa: E731
        jobs.append(("sam", al, lambda: sam, img_f, out / "labels_sam_auto" / f"{iid}.json", None, fl(r), iid))
        jobs.append(("ps", al_s, lambda k=k: seg(k), img_f, out / "labels_ps" / f"{iid}.json", f"real/ps/{iid}", fl(r), iid))
    for m in meta:
        r = raw_b.loc[m["image_id"]]
        k = "all" if args.smoke else fold_of[m["patient_id"]]
        png = WORK / "phantom" / f"{m['name']}.png"
        jobs.append(("ps", al_s, lambda k=k: seg(k), lambda png=png: imread(png), out / "labels_ps_ph" / f"{m['name']}.json",
                     f"phantom/ps/{m['name']}", fl(r), m["image_id"]))

    t0, n_new, times = time.time(), 0, {"sam": [], "ps": []}
    tasks = []
    for i, (tag, mod, sg, img_f, dst, key, flags, iid) in enumerate(jobs):
        if dst.exists():
            js = load_json(dst)
        else:
            img = img_f()
            t = time.perf_counter()
            js, _ = mod.label_image(img, det, sg(), iid, flags, verbose=False, fast_detect=True)
            times[tag].append(time.perf_counter() - t)
            save_json(dst, js)
            n_new += 1
        if key:
            src = IMG_DIR / f"{iid}.jpg" if key.startswith("real/") else WORK / "phantom" / f"{dst.stem}.png"
            tasks.append(dict(key=key, image=str(src), canthi=canthi(js)))
        if (i + 1) % 50 == 0:
            print(f"[{i + 1}/{len(jobs)}] {time.time() - t0:.0f}s", flush=True)
    (out / "tasks3.json").write_text(json.dumps(tasks, ensure_ascii=False), encoding="utf-8")
    med = {k: (sorted(v)[len(v) // 2] if v else None) for k, v in times.items()}
    print(f"새 라벨 {n_new}개 · 사진당 중앙값 {med} · jongmin 작업 {len(tasks)}개 (눈구석 없음 {sum(t['canthi'] is None for t in tasks)}) → {out}")


if __name__ == "__main__":
    main()
