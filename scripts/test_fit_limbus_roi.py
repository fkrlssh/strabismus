"""auto_label._fit_limbus_roi 자체 점검: 눈꺼풀에 위아래가 가린 홍채(기울어진 눈, OD·OS 방향)에서 원을 복원하는지,
눈구석이 홍채 좌우를 자른 눈은 None(→ IoU 맞춤으로 넘김)을 돌려주는지.
  python scripts/test_fit_limbus_roi.py
"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from auto_label import _fit_limbus_roi  # noqa: E402


def case(tilt_deg, med_on_right, c=(150.0, 98.0), r=58.0, expect_none=False):
    h, w = 220, 340
    eye = np.zeros((h, w), np.uint8)
    cv2.ellipse(eye, ((165, 100), (290, 92), tilt_deg), 1, -1)          # 안검열: 홍채 위·아래를 가림
    iris = np.zeros_like(eye)
    cv2.circle(iris, (int(round(c[0] * 16)), int(round(c[1] * 16))), int(round(r * 16)), 1, -1, shift=4)
    vis = (eye & iris).astype(bool)
    t = np.radians(tilt_deg)
    ends = [np.array([165, 100]) + s * 145 * np.array([np.cos(t), np.sin(t)]) for s in (-1, 1)]
    med, lat = (ends[1], ends[0]) if med_on_right else (ends[0], ends[1])
    out = _fit_limbus_roi(vis, eye.astype(bool), med, lat)
    if expect_none:
        assert out is None, ("눈구석에 잘린 홍채를 윤부로 맞춤", c, out)
        return 0.0
    assert out is not None, (tilt_deg, med_on_right)
    (x, y), rr = out
    err = np.hypot(x - c[0], y - c[1])
    assert err < 1.5 and abs(rr / r - 1) < 0.04, (tilt_deg, med_on_right, err, rr)
    return err


errs = [case(t, m) for t in (0, 6, -9) for m in (True, False)]
for cut in (4, 8, 12):     # 홍채가 안검열 오른쪽 끝(눈구석)에 cut px 만큼 잘림
    case(0, True, c=(165 + 145 - 58 + cut, 100.0), expect_none=True)
print("ok: max center error %.2f px" % max(errs))
