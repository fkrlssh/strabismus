"""2차 1단계 (strabismus 환경): 검증 세트 합성 영상과 눈구석 목록.

- 무작위 모드: phantom_check.py 와 같은 합성 (수평 ±12·20·30Δ, 양쪽 눈, 물리 상수 = gen_physics(이름))
- 시선 이동(version): phantom_check.py 와 같은 합성 (두 눈을 같은 쪽으로 20Δ, 수평·수직)
눈구석은 그 합성 사진의 빠른 자동 라벨(outputs/phantom_check/labels)에서. 설계 세트(고정 모드)는 1차 tasks.json 그대로 쓴다.
→ work/tasks2.json, work/phantom_meta2.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))
from common import IMG_DIR, LABELME_DIR, SIDES, imread, imwrite, load_json  # noqa: E402
import deviation as dv  # noqa: E402
import phantom_check as pc  # noqa: E402
from prepare import H_GRID, canthi  # noqa: E402

WORK = HERE / "work"


def main():
    (WORK / "phantom").mkdir(parents=True, exist_ok=True)
    base_cal = json.loads(json.dumps(dv.DEFAULT_CAL))
    raw = dv.raw_all(base_cal)
    cals = {pid: dv.calibrate(raw[raw["patient_id"] != pid], base_cal, verbose_notes=False) for pid in pc.BASE_PICK}
    bases = pc.pick_bases(raw)
    tasks, meta = [], []
    for b in bases.itertuples():
        img = imread(IMG_DIR / f"{b.image_id}.jpg")
        js = load_json(LABELME_DIR / f"{b.image_id}.json")
        cal = cals[b.patient_id]
        cases = [("random", s, "h", d) for s in SIDES for d in H_GRID] + [("version", "OU", a, d) for a, d in pc.VGRID]
        for mode, side, axis, dpd in cases:
            if mode == "random":
                tag = f"rnd_{side}_{axis}{dpd:+d}"
                L_i, L_c, _ = pc.gen_physics(f"{b.image_id}_{tag}")
                sim = pc.synth_rotation(img, js, side, axis, dpd, cal, L_i, L_c)[0]
            else:
                tag = f"ver_{axis}{dpd:+d}"
                sgn = {"OD": 1, "OS": -1} if axis == "h" else {"OD": 1, "OS": 1}
                sim = img
                for s in SIDES:
                    sim = pc.synth_rotation(sim, js, s, axis, sgn[s] * dpd, cal)[0]
            name = f"{b.image_id}_{tag}"
            jfast = load_json(pc.OUT_DIR / "labels" / f"{name}.json")
            png = WORK / "phantom" / f"{name}.png"
            imwrite(png, sim, [cv2.IMWRITE_PNG_COMPRESSION, 3])
            tasks.append(dict(key=f"phantom/{name}", image=str(png), canthi=canthi(jfast)))
            meta.append(dict(name=name, image_id=b.image_id, patient_id=b.patient_id, mode=mode, side=side,
                             axis=axis, dpd=dpd, age=getattr(b, "age", None)))
    (WORK / "tasks2.json").write_text(json.dumps(tasks, ensure_ascii=False), encoding="utf-8")
    (WORK / "phantom_meta2.json").write_text(json.dumps(meta, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"작업 {len(tasks)}개 (무작위 {sum(m['mode'] == 'random' for m in meta)}, 시선 이동 {sum(m['mode'] == 'version' for m in meta)}),"
          f" 눈구석 없음 {sum(t['canthi'] is None for t in tasks)}")


if __name__ == "__main__":
    main()
