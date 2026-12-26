"""눈 안에서 각막 중심이 어디에 있는지 재는 거리 모듈. 좌우는 모두 사진을 보는 사람 기준이다.

점 8개의 순서 (사진 왼쪽 눈 4개, 오른쪽 눈 4개)
    왼쪽 눈구석, 각막 왼쪽 끝, 각막 오른쪽 끝, 오른쪽 눈구석

u   = 왼쪽 눈구석에서 각막 중심까지의 거리 / 눈 너비 (0~1)
gap = u(사진 왼쪽 눈) - u(사진 오른쪽 눈). 클수록 두 눈이 코 쪽으로 모인 상태다.
사진 속 위치만 재며 사시 여부나 프리즘디옵터는 판정하지 않는다.
"""
import numpy as np

CORNERS = [0, 3, 4, 7]


def limbus_centers(points):
    p = np.asarray(points)
    return (p[..., [1, 5], :] + p[..., [2, 6], :]) * 0.5


def eye_axis(points):
    """두 눈의 눈구석 중점을 잇는 단위벡터. 고개가 옆으로 기운 만큼 함께 기운다."""
    p = np.asarray(points)
    mid = 0.5 * (p[[0, 4]] + p[[3, 7]])
    axis = mid[1] - mid[0]
    return axis / np.linalg.norm(axis)


def relative_positions(points):
    """두 눈의 u. 점의 가로 순서가 어긋나면 None."""
    p = np.asarray(points)
    a, b = p[[0, 4]], p[[3, 7]]
    mid = 0.5 * (a + b)
    axis = mid[1] - mid[0]
    x = p @ axis
    if axis[0] <= 0 or not np.all(np.diff(x) > 0):
        return None
    return ((limbus_centers(p) - a) @ axis) / ((b - a) @ axis)


def check_points(points):
    """좌표가 눈 모양으로 성립하는지 확인한다. 문제가 없으면 빈 문자열."""
    p = np.asarray(points)
    if p.shape != (8, 2) or not np.isfinite(p).all():
        return 'invalid'
    if relative_positions(p) is None:
        return 'point_order'
    widths = np.linalg.norm(p[[3, 7]] - p[[0, 4]], axis=-1)
    diameter = np.linalg.norm(p[[2, 6]] - p[[1, 5]], axis=-1)
    if np.any((diameter/widths < .18) | (diameter/widths > .81)):
        return 'iris_size'
    if widths.min()/widths.max() < .52:
        return 'eye_width'
    return ''


def measure(points, baseline=None):
    """한 사진의 거리 측정값. baseline은 같은 아이의 기준 사진에서 얻은 (왼쪽 u, 오른쪽 u)다."""
    p = np.asarray(points, dtype=float)
    problem = check_points(p)
    if problem:
        return dict(status=problem)
    axis = eye_axis(p)
    u = relative_positions(p)
    width = (p[[3, 7]] - p[[0, 4]]) @ axis
    diameter = (p[[2, 6]] - p[[1, 5]]) @ axis
    result = dict(status='ok', u_left=float(u[0]), u_right=float(u[1]),
                  gap_pp=float(100*(u[0]-u[1])), common_pp=float(100*(u.mean()-.5)),
                  eye_width_px=width.tolist(), limbus_diameter_px=diameter.tolist(),
                  # 가림이나 검출 실패를 찾는 보조값. 좌우가 크게 다르면 다시 확인한다.
                  limbus_ratio=float(diameter.min()/diameter.max()),
                  roll_deg=float(np.degrees(np.arctan2(axis[1], axis[0]))))
    if baseline is not None:
        b = np.asarray(baseline, dtype=float)
        if b.shape != (2,) or not np.all((b > 0) & (b < 1)):
            raise ValueError('baseline은 0과 1 사이의 두 값이어야 합니다')
        shift = 100*(u-b)
        result.update(shift_pp=shift.tolist(), gap_change_pp=float(shift[0]-shift[1]))
    return result


def point_errors(reference, predicted):
    """눈 너비 대비 점 오차(%)를 사진별로 돌려준다."""
    reference, predicted = np.asarray(reference), np.asarray(predicted)
    width = np.linalg.norm(reference[:, [3, 7]] - reference[:, [0, 4]], axis=-1)
    nme = np.linalg.norm(reference-predicted, axis=-1) / np.repeat(width, 4, axis=1)
    center = np.linalg.norm(limbus_centers(reference)-limbus_centers(predicted), axis=-1) / width
    return dict(points_nme_pct=100*nme.mean(1), corners_nme_pct=100*nme[:, CORNERS].mean(1),
                center_nme_pct=100*center.mean(1))


def position_errors(reference, predicted):
    """u와 gap의 절대오차(%p)를 사진별로 돌려준다. 점 순서가 어긋난 사진은 NaN."""
    def positions(rows):
        rows = [relative_positions(p) for p in rows]
        return np.array([[np.nan, np.nan] if u is None else u for u in rows])
    delta = 100*(positions(predicted)-positions(reference))
    return dict(u_mae_pp=np.abs(delta).mean(1), gap_mae_pp=np.abs(delta[:, 0]-delta[:, 1]))
