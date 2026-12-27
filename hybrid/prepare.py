"""1단계 (strabismus 환경): 팀원 분할에 넣을 사진과 눈구석 목록 만들기.

- 실제 사진 53장: data/images + 우리 라벨(data/labelme)의 눈구석
- 팬텀: phantom_check.py 와 같은 바탕 사진·같은 합성(수평 고정 모드 ±12·20·30Δ, 양쪽 눈) + 바탕 사진.
  합성 영상은 work/phantom/*.png 로 저장(무손실), 눈구석은 그 합성 사진의 빠른 자동 라벨(outputs/phantom_check/labels)에서.
→ work/tasks.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))
from common import IMG_DIR, LABELME_DIR, SIDES, imread, imwrite, load_json, parse_labelme  # noqa: E402
import deviation as dv  # noqa: E402
import phantom_check as pc  # noqa: E402

WORK = HERE / "work"
H_GRID = [d for a, d in pc.GRID if a == "h"]


def canthi(js):
    """우리 라벨 → {OD: (안쪽, 바깥), OS: (안쪽, 바깥)} (영상 좌표). 라벨이 없으면 None."""
    E = parse_labelme(js)["eyes"]
    if any(E[s]["eye"] is None for s in SIDES):
        return None
    return {s: [list(map(float, p)) for p in dv._canthi(E[s], s)] for s in SIDES}


def main():
    WORK.mkdir(exist_ok=True)
    (WORK / "phantom").mkdir(exist_ok=True)
    tasks = []
    for jp in sorted(LABELME_DIR.glob("*.json")):
        c = canthi(load_json(jp))
        tasks.append(dict(key=f"real/{jp.stem}", image=str(IMG_DIR / f"{jp.stem}.jpg"), canthi=c))

    base_cal = json.loads(json.dumps(dv.DEFAULT_CAL))
    raw = dv.raw_all(base_cal)
    cals = {pid: dv.calibrate(raw[raw["patient_id"] != pid], base_cal, verbose_notes=False) for pid in pc.BASE_PICK}
    bases = pc.pick_bases(raw)
    meta = []
    for b in bases.itertuples():
        img = imread(IMG_DIR / f"{b.image_id}.jpg")
        js = load_json(LABELME_DIR / f"{b.image_id}.json")
        cal = cals[b.patient_id]
        cases = [("base", "0", None, 0)] + [("fixed", s, "h", d) for s in SIDES for d in H_GRID]
        for mode, side, axis, dpd in cases:
            tag = "base" if mode == "base" else f"{side}_{axis}{dpd:+d}"
            sim = img if axis is None else pc.synth_rotation(img, js, side, axis, dpd, cal)[0]
            name = f"{b.image_id}_{tag}"
            jfast = load_json(pc.OUT_DIR / "labels" / f"{name}.json")
            png = WORK / "phantom" / f"{name}.png"
            imwrite(png, sim, [cv2.IMWRITE_PNG_COMPRESSION, 3])
            tasks.append(dict(key=f"phantom/{name}", image=str(png), canthi=canthi(jfast)))
            meta.append(dict(name=name, image_id=b.image_id, patient_id=b.patient_id, mode=mode, side=side,
                             axis=axis or "-", dpd=dpd, age=getattr(b, "age", None)))
    (WORK / "tasks.json").write_text(json.dumps(tasks, ensure_ascii=False), encoding="utf-8")
    (WORK / "phantom_meta.json").write_text(json.dumps(meta, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"작업 {len(tasks)}개 (실제 {sum(t['key'].startswith('real/') for t in tasks)}, 팬텀 {len(meta)}),"
          f" 눈구석 없음 {sum(t['canthi'] is None for t in tasks)}")


if __name__ == "__main__":
    main()
