"""Stage 1 준비. AI Hub 성인 사진에서 RGB 눈 영상과 홍채·공막 라벨을 만든다.

webcam_env에서 실행한다 (MediaPipe 필요). 예:
    python prepare_adult_rgb.py --ts <TS.zip> --tl <TL.zip> --out ../runs/adult_rgb

AI Hub에는 홍채·공막 라벨이 없다. MediaPipe가 추정한 홍채 원과 눈꺼풀 윤곽으로 대신한다.
    2 홍채 = 홍채 원 안쪽이면서 눈꺼풀 사이 (동공 포함)
    1 공막 = 눈꺼풀 사이의 나머지 (눈물언덕 포함)
    0 배경
동공은 성인 눈 너비가 대개 40픽셀대라 경계를 믿을 수 없어 만들지 않는다.
중간에 멈추면 같은 명령을 다시 실행해 이어서 한다.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import copy
import hashlib
import json
from pathlib import Path
import sys
import threading

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent/'eye_position')]

from distance import check_points
from limbus import CROP_H, CROP_W, crop_eye
from strabismus import eye_matrices

# 사진 왼쪽 눈, 오른쪽 눈: (왼쪽 눈구석, 오른쪽 눈구석, 홍채 중심, 눈꺼풀 윤곽)
EYES = ((33, 133, 468, (33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7)),
        (362, 263, 473, (362, 398, 384, 385, 386, 387, 388, 466, 263, 249, 390, 373, 374, 380, 381, 382)))


def find_face(model, mp, image):
    """기존 prepare.extract와 같은 방향 보정과 두 번 검출 확인. (RGB 사진, 478점) 또는 제외 이유."""
    from prepare import detect
    for rotation in (1, 0, 3, 2) if image.shape[1] > image.shape[0] else (0, 1, 3, 2):
        rgb = np.ascontiguousarray(np.rot90(image, rotation)[:, :, ::-1])
        lm = detect(model, mp, rgb)
        if lm is None or len(lm) < 478:
            continue
        dx, dy = lm[263]-lm[33]
        if dx > 60 and abs(dy) < .32*dx and lm[152, 1] > lm[1, 1]:
            break
    else:
        return 'face_or_pose'
    h, w = rgb.shape[:2]
    center = (lm[33]+lm[263])/2
    x, y = np.maximum(0, np.floor(center-[1.25*dx, 1.05*dx])).astype(int)
    x2, y2 = np.minimum([w, h], np.ceil(center+[1.25*dx, 1.45*dx])).astype(int)
    if x2 <= x or y2 <= y:
        return 'face_window'
    refined = detect(model, mp, rgb[y:y2, x:x2])
    if refined is None or len(refined) < 478:
        return 'second_pass'
    refined += np.array([x, y], dtype=np.float32)
    ix = [33, 133, 362, 263, 468, 473]
    if np.linalg.norm(refined[ix]-lm[ix], axis=1).max() > .055*dx:
        return 'unstable'
    return rgb, refined


def fill(polygon, matrix):
    p = polygon @ matrix[:, :2].T+matrix[:, 2]
    mask = np.zeros((CROP_H, CROP_W), np.uint8)
    cv2.fillPoly(mask, [np.round(p*16).astype(np.int32)], 1, shift=4)
    return mask


def eye_samples(model, mp, image):
    """(두 눈의 RGB, 두 눈의 라벨) 또는 제외 이유."""
    found = find_face(model, mp, image)
    if isinstance(found, str):
        return found
    rgb, lm = found
    lm = lm.astype(float)
    points = []
    for a, b, iris, _ in EYES:
        ring = lm[iris+1:iris+5]
        points += [lm[a], ring[ring[:, 0].argmin()], ring[ring[:, 0].argmax()], lm[b]]
    problem = check_points(np.array(points))
    if problem:
        return problem
    images, masks = [], []
    angle = np.linspace(0, 2*np.pi, 90, endpoint=False)
    for (a, b, iris, lid), m in zip(EYES, eye_matrices(points)):
        upper, lower = lm[lid[4]], lm[lid[12]]
        if np.linalg.norm(upper-lower) < .14*np.linalg.norm(lm[b]-lm[a]):
            return 'low_aperture'
        center = lm[iris]
        radius = np.linalg.norm(lm[iris+1:iris+5]-center, axis=1).mean()
        opening = fill(lm[list(lid)], m)
        disk = fill(center+radius*np.column_stack([np.cos(angle), np.sin(angle)]), m)
        images.append(crop_eye(rgb, m))
        masks.append(opening*(1+disk))
    return np.stack(images), np.stack(masks)


def main(args):
    import mediapipe as mp
    from gaze_features import TASK, detector, read_rows
    from prepare_adult import adult_inventory
    from ts_archive import TSArchive
    cv2.setNumThreads(1)
    archive = TSArchive(args.ts)
    members, selected, split, _ = adult_inventory(archive, args.tl, read_rows(args.source))
    if args.limit:
        selected = selected[:args.limit]
    info = dict(teacher='MediaPipe FaceLandmarker, pseudo-labels', classes=['background', 'sclera', 'iris+pupil'],
                teacher_sha256=hashlib.sha256(TASK.read_bytes()).hexdigest(), crop=[CROP_W, CROP_H],
                photos=len(selected), split_by_subject=split,
                selection=hashlib.sha256('\n'.join(selected).encode()).hexdigest())
    args.out.mkdir(parents=True, exist_ok=True)
    record = args.out/'index.json'
    if record.exists():
        if json.loads(record.read_text(encoding='utf-8')) != info:
            raise ValueError('입력이나 설정이 이전 실행과 다릅니다. 새 --out 폴더를 쓰세요')
    elif any(args.out.iterdir()):
        raise ValueError('--out은 빈 폴더여야 합니다')
    else:
        record.write_text(json.dumps(info), encoding='utf-8')
    local, workers = threading.local(), []

    def process(key):
        if not hasattr(local, 'reader'):
            local.reader = copy.copy(archive).__enter__()
            local.model = detector(TASK)
            workers.append((local.reader, local.model))
        image = cv2.imdecode(np.frombuffer(local.reader.read(members[key]), np.uint8), cv2.IMREAD_COLOR)
        return 'decode' if image is None else eye_samples(local.model, mp, image)

    counts = Counter()
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for i in range(0, len(selected), 128):
                keys, part = selected[i:i+128], args.out/f'part_{i//128:04d}.npz'
                if not part.exists():
                    rows = list(pool.map(process, keys))
                    good = [(k, r) for k, r in zip(keys, rows) if not isinstance(r, str)]
                    shape = (len(good), 2, CROP_H, CROP_W)
                    temporary = args.out/'writing.partial'
                    with temporary.open('wb') as f:
                        np.savez_compressed(f, status=[r if isinstance(r, str) else 'ok' for r in rows],
                                            stem=np.array([k for k, _ in good], dtype=str),
                                            image=np.array([r[0] for _, r in good], np.uint8).reshape(*shape, 3),
                                            mask=np.array([r[1] for _, r in good], np.uint8).reshape(shape))
                    temporary.replace(part)
                with np.load(part, allow_pickle=False) as f:
                    counts.update(f['status'].tolist())
                print(sum(counts.values()), '/', len(selected), dict(counts), flush=True)
    finally:
        for reader, model in workers:
            reader.__exit__(None, None, None)
            model.close()
    (args.out/'manifest.json').write_text(json.dumps(dict(info, counts=dict(counts)), indent=2), encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--ts', type=Path, required=True)
    parser.add_argument('--tl', type=Path, required=True)
    parser.add_argument('--source', type=Path, default=HERE.parent/'runs/ts_neutral/features.csv')
    parser.add_argument('--out', type=Path, default=HERE.parent/'runs/adult_rgb')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--limit', type=int, default=0, help='앞의 몇 장만 시험할 때 사용')
    main(parser.parse_args())
