"""공통 상수 / 입출력 유틸.

좌우 규칙
---------
정면 사진(거울 반전 없음) 기준으로 **영상 왼쪽 눈 = 환자 우안(OD)**, **영상 오른쪽 눈 = 환자 좌안(OS)**.
코쪽(nasal) / 귀쪽(temporal) 방향도 이 규칙으로 계산한다.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "dataset"                 # 원본 (절대 수정하지 않음)
DATA_DIR = ROOT / "data"                   # 학습용 산출물
IMG_DIR = DATA_DIR / "images"              # ASCII 파일명 사본
LABELME_DIR = DATA_DIR / "labelme"         # 라벨 원본(source of truth, 수정 가능)
MASK_DIR = DATA_DIR / "masks"
YOLO_LABEL_DIR = DATA_DIR / "labels"       # Ultralytics 규칙: images/ <-> labels/
YOLO_DIR = DATA_DIR / "yolo"
COCO_DIR = DATA_DIR / "coco"
CSV_DIR = DATA_DIR / "csv"
OVERLAY_DIR = DATA_DIR / "overlays"
CLINICAL_DIR = DATA_DIR / "clinical"       # PDF(검안 기록)에서 옮긴 임상 정답값
MODEL_PATH = ROOT / "models" / "face_landmarker.task"

SIDES = ("OD", "OS")
SIDE_KO = {"OD": "우안", "OS": "좌안"}

# 평균 성인/학령기 아동 수평 홍채 직경(HVID, mm) - 픽셀→mm 환산용 가정값
HVID_MM = 11.7

# ---------------------------------------------------------------- 진단 라벨
# 폴더명 진단 → 코드. 수직(상/하) 과 정상은 현재 데이터에 폴더가 없지만 추가될 때를 위해 정의.
# id 는 DIAGNOSIS_ORDER / DIRECTION_ID 순서로 고정 (기존 id 유지, 새 항목은 뒤에 추가).
DIAGNOSIS = {
    "내사시": dict(code="ET", en="esotropia", direction="eso", dev_type="tropia"),
    "외사시": dict(code="XT", en="exotropia", direction="exo", dev_type="tropia"),
    "외사위": dict(code="XP", en="exophoria", direction="exo", dev_type="phoria"),
    "사위": dict(code="P", en="phoria", direction="unspecified", dev_type="phoria"),
    "외편위": dict(code="XD", en="exodeviation", direction="exo", dev_type="unspecified"),
    "내사위": dict(code="EP", en="esophoria", direction="eso", dev_type="phoria"),
    "내편위": dict(code="ED", en="esodeviation", direction="eso", dev_type="unspecified"),
    "상사시": dict(code="HT", en="hypertropia", direction="hyper", dev_type="tropia"),
    "하사시": dict(code="HoT", en="hypotropia", direction="hypo", dev_type="tropia"),
    "상사위": dict(code="HP", en="hyperphoria", direction="hyper", dev_type="phoria"),
    "하사위": dict(code="HoP", en="hypophoria", direction="hypo", dev_type="phoria"),
    "정상": dict(code="N", en="normal", direction="ortho", dev_type="none"),
}
DIAGNOSIS_ORDER = ["ET", "XT", "XP", "P", "XD", "EP", "ED", "HT", "HoT", "HP", "HoP", "N"]   # diagnosis_id 순서
DIRECTION_ID = {"eso": 0, "exo": 1, "hyper": 2, "hypo": 3, "ortho": 4, "unspecified": -1}
DEV_TYPE_ID = {"phoria": 0, "tropia": 1, "none": 2, "unspecified": -1}
SEX = {"남": "M", "여": "F"}

# ---------------------------------------------------------------- 라벨 정의
# LabelMe 에서 사용하는 기본 라벨 (실제 라벨명 = f"{part}_{side}", 예: iris_OD)
LABELME_PARTS = {
    "eye": ("polygon", "안검열(눈꺼풀 사이로 보이는 안구 전체: 흰자위+홍채, 누소구 포함)"),
    "iris": ("circle", "홍채 - 각막윤부(limbus) 경계 원. 눈꺼풀에 가려진 부분까지 포함한 전체 원"),
    "pupil": ("circle", "동공 - 홍채 안쪽 검은 원"),
    "reflex": ("polygon", "주 각막반사광(Hirschberg 측정용 광원 반사, 눈당 최대 1개)"),
    "glint": ("polygon", "기타 각막 반사광(창문·조명 등 2차 반사, 0개 이상)"),
    "medial_canthus": ("point", "내안각(코쪽 눈꼬리)"),
    "lateral_canthus": ("point", "외안각(귀쪽 눈꼬리)"),
}
LABELME_LABELS = [f"{p}_{s}" for s in SIDES for p in LABELME_PARTS]

# 이미지 단위 플래그 (LabelMe flags)
IMAGE_FLAGS = ["glasses", "trial_frame", "face_mask", "reviewed", "exclude"]

# 시맨틱 마스크 클래스 (픽셀값 = id, 서로 배타적, 아래 순서대로 덧칠)
SEMANTIC_CLASSES = [
    (0, "background", "배경", (0, 0, 0)),
    (1, "sclera", "흰자위(공막) = 안검열 - 홍채", (255, 255, 255)),
    (2, "iris", "홍채(보이는 부분, 동공 제외)", (0, 170, 0)),
    (3, "pupil", "동공(보이는 부분)", (220, 0, 0)),
    (4, "corneal_reflex", "주 각막반사광", (0, 255, 255)),
    (5, "glint", "기타 반사광", (255, 0, 255)),
]
# 좌우 마스크: 0 배경, 1 OD 안검열, 2 OS 안검열
SIDE_CLASSES = [(0, "background"), (1, "eye_OD"), (2, "eye_OS")]

# COCO / YOLO 인스턴스 카테고리 (YOLO id = COCO id - 1)
INSTANCE_CLASSES = [
    (1, "eye"), (2, "sclera"), (3, "iris"), (4, "pupil"), (5, "corneal_reflex"), (6, "glint"),
]
# COCO eye 키포인트
EYE_KEYPOINTS = ["medial_canthus", "lateral_canthus", "iris_center", "pupil_center", "reflex_center"]

# ---------------------------------------------------------------- 파일명 파싱
_FOLDER_RE = re.compile(r"^(?P<pid>\d+)_(?P<dx>[^_]+)_(?P<age>\d+)세(?P<sex>[남여])$")
_FILE_RE = re.compile(r"^(?P<pid>\d+)_(?P<visit>\d+)_(?P<date>\d{4}-\d{2}-\d{2})$")


def parse_folder(name: str) -> dict:
    m = _FOLDER_RE.match(name)
    if not m:
        raise ValueError(f"폴더명 형식 오류: {name} (예: 01_내사시_12세남)")
    dx = m["dx"]
    if dx not in DIAGNOSIS:
        raise ValueError(f"알 수 없는 진단명: {dx} (common.DIAGNOSIS 에 추가 필요)")
    info = DIAGNOSIS[dx]
    return dict(
        patient_id=m["pid"], diagnosis_ko=dx, diagnosis_code=info["code"], diagnosis_en=info["en"],
        diagnosis_id=DIAGNOSIS_ORDER.index(info["code"]),
        deviation_direction=info["direction"], direction_id=DIRECTION_ID[info["direction"]],
        deviation_type=info["dev_type"], deviation_type_id=DEV_TYPE_ID[info["dev_type"]],
        age=int(m["age"]), sex=SEX[m["sex"]],
    )


def parse_filename(stem: str) -> dict:
    m = _FILE_RE.match(stem)
    if not m:
        raise ValueError(f"파일명 형식 오류: {stem} (예: 01_01_2025-09-20)")
    return dict(visit_no=int(m["visit"]), date=m["date"])


def list_raw_images() -> list[tuple[Path, dict]]:
    """dataset/<환자폴더>/<이미지> 를 순회하며 (경로, 메타) 반환."""
    out = []
    for folder in sorted(p for p in RAW_DIR.iterdir() if p.is_dir()):
        meta_f = parse_folder(folder.name)
        for img in sorted(folder.glob("*.jp*g")) + sorted(folder.glob("*.png")):
            meta = dict(meta_f)
            meta.update(parse_filename(img.stem))
            if not img.stem.startswith(meta["patient_id"] + "_"):
                raise ValueError(f"파일명 환자번호가 폴더와 다름: {img}")
            meta["image_id"] = img.stem
            meta["original_path"] = img.relative_to(ROOT).as_posix()
            meta["folder"] = folder.name
            out.append((img, meta))
    return out


# ---------------------------------------------------------------- 이미지 I/O (한글 경로 안전)
def imread(path: Path | str, flags=cv2.IMREAD_COLOR) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, flags)
    if img is None:
        raise IOError(f"이미지를 읽을 수 없음: {path}")
    return img


def imwrite(path: Path | str, img: np.ndarray, params=None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(path.suffix, img, params or [])
    if not ok:
        raise IOError(f"이미지를 저장할 수 없음: {path}")
    buf.tofile(str(path))


# ---------------------------------------------------------------- LabelMe 파싱
def parse_labelme(js: dict) -> dict:
    """LabelMe JSON → {'eyes': {OD: {...}, OS: {...}}, 'unknown': [...]}.

    eye: (N,2) 다각형 / iris, pupil: (중심(2,), 반경) / reflex, glint: 다각형 목록 / 안각: (2,) 점
    """
    eyes = {s: dict(eye=None, iris=None, pupil=None, pupil_estimated=False, reflex=[], glint=[],
                    medial_canthus=None, lateral_canthus=None) for s in SIDES}
    unknown = []
    for sh in js.get("shapes", []):
        label = sh["label"]
        part, _, side = label.rpartition("_")
        if side not in SIDES or part not in LABELME_PARTS:
            unknown.append(label)
            continue
        pts = np.asarray(sh["points"], np.float64)
        st = sh.get("shape_type", "polygon")
        e = eyes[side]
        if part in ("iris", "pupil"):
            if st != "circle" or len(pts) < 2:
                unknown.append(f"{label}({st})")
                continue
            e[part] = (pts[0], float(np.linalg.norm(pts[1] - pts[0])))
            if part == "pupil":
                e["pupil_estimated"] = "estimated" in (sh.get("description") or "")
        elif part == "eye":
            if len(pts) >= 3:
                e["eye"] = pts
        elif part in ("reflex", "glint"):
            if len(pts) >= 3:
                e[part].append(pts)
        else:  # 안각 점
            e[part] = pts[0]
    return dict(eyes=eyes, unknown=unknown)


def load_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
