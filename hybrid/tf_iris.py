"""2단계 (tf_compare 환경): 팀원 U-Net(Stage 2) + 윤부 복원으로 홍채 원 구하기.

눈 자르기는 우리 라벨의 눈구석으로 한다. 팀원 strabismus.measure_photo 를 그대로 쓴다
(6가지 시점 중앙값, EED 검증군으로 정한 흔들림 기준 = metrics.json limits).
→ work/jm_iris.json  {key: {status, confidence, warnings, OD: [cx, cy, r], OS: [...], t_s}}

    python -I tf_iris.py [tasks.json jm_iris.json]   # 일괄
    python -I tf_iris.py --serve                     # 비교 데모용 상주 (한 줄 입력 → '@@' 한 줄 출력)
"""
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
V = HERE.parent / "teammates" / "jongmin"      # 종민 코드 사본 (git 제외, README 로 복원)
sys.path.insert(0, str(V / "eye_training"))

import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402

import limbus as lb  # noqa: E402
import strabismus as sb  # noqa: E402

WORK = HERE / "work"


def build():   # 팀원 노트북 cell 8 그대로
    l = tf.keras.layers

    def block(x, ch, stride=1):
        x = l.Conv2D(ch, 3, strides=stride, padding='same', use_bias=False)(x)
        x = l.BatchNormalization(momentum=.9)(x)
        return l.Activation('relu')(x)
    inputs = l.Input((lb.CROP_H, lb.CROP_W, 3), dtype='float32', name='eye_rgb_0_255')
    x = l.Rescaling(1/127.5, offset=-1)(inputs)
    skips = []
    for ch in (24, 40, 64, 96):
        x = block(block(x, ch, 2), ch)
        skips.append(x)
    x = block(block(x, 128, 2), 128)
    for skip, ch in zip(skips[::-1], (96, 64, 40, 32)):
        x = l.UpSampling2D(interpolation='bilinear')(x)
        x = block(block(l.Concatenate()([skip, x]), ch), ch)
    x = l.UpSampling2D(interpolation='bilinear')(l.Conv2D(3, 1)(x))
    return tf.keras.Model(inputs, l.Softmax(name='probabilities')(x), name='eye_segmentation')


def predictor(net, batch=24):
    @tf.function(input_signature=[tf.TensorSpec((None, lb.CROP_H, lb.CROP_W, 3), tf.float32)], autograph=False)
    def run(x):
        return net(x, training=False)
    return lambda images: np.concatenate([run(images[i:i+batch].astype('float32')).numpy()
                                          for i in range(0, len(images), batch)])


def eight_points(c):
    """우리 눈구석 → 팀원 8점 (사진 왼쪽부터: OD 바깥, 각막, 각막, OD 안쪽, OS 안쪽, 각막, 각막, OS 바깥).
    measure_photo 는 눈구석 4점(0·3·4·7)만 쓴다. 각막 자리는 눈구석 사이를 채운 값(쓰이지 않음)."""
    od_in, od_out = map(np.asarray, c["OD"])
    os_in, os_out = map(np.asarray, c["OS"])
    lerp = lambda a, b, t: a + (b - a) * t  # noqa: E731
    return np.array([od_out, lerp(od_out, od_in, 1/3), lerp(od_out, od_in, 2/3), od_in,
                     os_in, lerp(os_in, os_out, 1/3), lerp(os_in, os_out, 2/3), os_out], float)


def load_segment():
    limits = json.loads((V / "runs/pipeline_20261224_161209/metrics.json").read_text(encoding="utf-8"))["limits"]
    sb.LIMITS.update(limits)
    net = build()
    net.load_weights(str(V / "runs/pipeline_20261224_152519/stage2.h5"))
    return predictor(net)


def measure(segment, image, canthi):
    """사진 1장 → {status, confidence, warnings, OD: [cx, cy, r], OS: [...], t_s}."""
    t0 = time.perf_counter()
    if canthi is None:
        return dict(status="no_canthi")
    rgb = sb.read_rgb(image)
    if rgb is None:
        return dict(status="unreadable")
    m = sb.measure_photo(segment, rgb, eight_points(canthi))
    row = dict(status=m["status"], confidence=m["confidence"], warnings=m.get("warnings", ""))
    if m["status"] == "ok":
        d = m["limbus_diameter_px"]
        row["OD"] = [float(v) for v in (*m["center_left"], d[0] / 2)]
        row["OS"] = [float(v) for v in (*m["center_right"], d[1] / 2)]
        row["gap_spread_pp"] = float(m["gap_spread_pp"])
    row["t_s"] = time.perf_counter() - t0
    return row


def serve():
    """비교 데모(demo_compare.py)용: 모델을 한 번만 올리고 표준입력 한 줄(JSON {image, canthi})마다
    '@@' + 결과 JSON 한 줄을 표준출력에 쓴다. 빈 줄이나 입력 끝이면 끝낸다."""
    segment = load_segment()
    print("@@" + json.dumps(dict(ready=True)), flush=True)
    for line in sys.stdin:
        if not line.strip():
            break
        try:
            q = json.loads(line)
            row = measure(segment, q["image"], q.get("canthi"))
        except Exception as ex:  # noqa: BLE001
            row = dict(status="error", error=f"{type(ex).__name__}: {ex}")
        print("@@" + json.dumps(row, default=float), flush=True)


def main():
    segment = load_segment()
    src, dst = (sys.argv[1:3] + ["tasks.json", "jm_iris.json"][len(sys.argv[1:3]):])  # 2차: tasks2.json jm_iris2.json
    tasks = json.loads((WORK / src).read_text(encoding="utf-8"))
    out = {}
    for i, t in enumerate(tasks):
        row = out[t["key"]] = measure(segment, t["image"], t["canthi"])
        if "t_s" in row and i % 25 == 0:
            print(i, t["key"], row["status"], row.get("confidence"), f"{row['t_s']:.2f}s", flush=True)
    (WORK / dst).write_text(json.dumps(out), encoding="utf-8")
    st = {}
    for v in out.values():
        st[v["status"] + "/" + v.get("confidence", "")] = st.get(v["status"] + "/" + v.get("confidence", ""), 0) + 1
    print("저장 work/" + dst, st)


if __name__ == "__main__":
    serve() if sys.argv[1:2] == ["--serve"] else main()
