"""Stage 4. 양안 사진에서 가려진 홍채 중심을 찾아 두 눈의 상대 위치와 신뢰도를 계산한다.

좌우는 모두 사진을 보는 사람 기준이다.
    u        왼쪽 눈구석에서 홍채 중심까지 / 눈 너비 (0~1)
    gap      u(사진 왼쪽 눈) - u(사진 오른쪽 눈). 클수록 두 눈이 코 쪽으로 모인 상태
    vertical 눈구석 중점에서 홍채 중심까지의 상하 거리 / 눈 너비. 아래가 +

판정(Reference)은 가림검사로 정위가 확인된 대조군이 있어야만 쓸 수 있다.
"""
import cv2
import numpy as np

from distance import eye_axis
from limbus import (CROP_H, CROP_W, crop_eye, eye_matrix, fit_pair, mask_contour, to_photo)

IRIS = 2   # 분할 모델의 출력 순서: 0 배경, 1 공막, 2 홍채(동공 포함)

# 같은 눈을 (배율, 가로 이동, 세로 이동, 좌우 반전)만 바꿔 여러 번 잰다. 흩어진 정도가 신뢰도다.
VIEWS = ((1., 0., 0., False), (1., 0., 0., True), (.94, 0., .03, False),
         (1.06, 0., -.03, True), (1., .04, 0., False), (1., -.04, 0., True))

# 임시 기준이다. 노트북에서 EED 검증군으로 spread 두 값을 다시 정한다.
LIMITS = dict(min_views=4, min_arc_deg=40., min_visible=.5, max_radius_ratio=1.10,
              max_gap_spread_pp=1.5, max_vertical_spread_pp=2.5)


def read_rgb(path):
    """Windows의 한글 경로에서도 읽히도록 파일을 먼저 바이트로 읽는다."""
    with open(path, 'rb') as f:
        image = cv2.imdecode(np.frombuffer(f.read(), np.uint8), cv2.IMREAD_COLOR)
    return None if image is None else cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def eye_matrices(points, view=VIEWS[0]):
    """8점 중 눈구석 네 점만 써서 두 눈을 같은 배율로 자르는 변환 두 개를 만든다."""
    p = np.asarray(points, dtype=float)
    axis = eye_axis(p)
    width = float(((p[[3, 7]]-p[[0, 4]]) @ axis).mean())
    zoom, dx, dy, flip = view
    return [eye_matrix(p[i], p[i+3], axis, width, zoom, (dx, dy), flip) for i in (0, 4)]


def positions(points, centers):
    """홍채 중심 두 개를 눈구석 기준의 상대 위치로 바꾼다."""
    p, c = np.asarray(points, dtype=float), np.asarray(centers, dtype=float)
    axis = eye_axis(p)
    down = np.array([-axis[1], axis[0]])
    a, b = p[[0, 4]], p[[3, 7]]
    width = (b-a) @ axis
    u = ((c-a) @ axis)/width
    v = ((c-(a+b)/2) @ down)/width
    return u, v


def fit_photo(probabilities, matrices):
    """두 눈의 홍채 확률 지도 → 윤부 타원 → 원본 사진 좌표의 중심. 실패하면 이유를 돌려준다."""
    fits = fit_pair([mask_contour(q) for q in probabilities])
    bad = next((f['status'] for f in fits if f['status'] != 'ok'), None)
    if bad:
        return bad, None, fits
    return 'ok', np.array([to_photo(f['center'], m) for f, m in zip(fits, matrices)]), fits


def measure_photo(predict, rgb, points, limits=None):
    """사진 한 장의 측정값.

    predict(images) -> (n, 높이, 너비, 3) 확률. points는 눈구석 네 점이 들어 있는 8점이다.
    각막 네 점은 쓰지 않는다. status가 ok가 아니면 다시 찍거나 직접 확인한다.
    """
    limits = dict(LIMITS, **(limits or {}))
    matrices = [eye_matrices(points, view) for view in VIEWS]
    crops = np.stack([crop_eye(rgb, m) for pair in matrices for m in pair])
    iris = np.asarray(predict(crops))[..., IRIS].reshape(len(VIEWS), 2, CROP_H, CROP_W)
    centers, fits, reasons = [], [], []
    for probability, pair in zip(iris, matrices):
        status, center, fit = fit_photo(probability, pair)
        if status == 'ok':
            u, _ = positions(points, center)
            if np.any((u <= 0) | (u >= 1)):
                status = 'outside_eye'
        if status == 'ok':
            centers.append(center)
            fits.append(fit)
        else:
            reasons.append(status)
    if len(centers) < limits['min_views']:
        return dict(status=max(set(reasons), key=reasons.count), confidence='retake', views=len(centers))
    center = np.median(centers, axis=0)
    u, v = positions(points, center)
    each = [positions(points, c) for c in centers]
    gap_spread = 100*np.std([a[0]-a[1] for a, _ in each])
    vertical_spread = 100*np.std([b[0]-b[1] for _, b in each])
    get = lambda f: np.median([[f(eye) for eye in fit] for fit in fits], axis=0)
    arc = get(lambda e: min(e['arc_left_deg'], e['arc_right_deg']))
    visible = get(lambda e: e['visible_ratio'])
    single = get(lambda e: e['single_radius'])
    ratio = float(np.median([max(f[0]['single_radius'], f[1]['single_radius'])
                             / min(f[0]['single_radius'], f[1]['single_radius']) for f in fits]))
    warnings = [name for name, bad in (
        ('little_limbus', arc.min() < limits['min_arc_deg']),
        ('covered', visible.min() < limits['min_visible']),
        ('size_difference', ratio > limits['max_radius_ratio']),
        ('unstable_gap', gap_spread > limits['max_gap_spread_pp']),
        ('unstable_vertical', vertical_spread > limits['max_vertical_spread_pp'])) if bad]
    # 상하 값만 흔들리면 가로 측정은 그대로 쓸 수 있다
    horizontal = [w for w in warnings if w != 'unstable_vertical']
    scale = np.linalg.norm(matrices[0][0][:, 0])
    return dict(status='ok', confidence='low' if horizontal else 'good',
                vertical_confidence='low' if warnings else 'good', warnings=';'.join(warnings),
                views=len(centers), center_left=center[0].tolist(), center_right=center[1].tolist(),
                limbus_diameter_px=(2*single/scale).tolist(),
                u_left=float(u[0]), u_right=float(u[1]), gap_pp=float(100*(u[0]-u[1])),
                vertical_left_pp=float(100*v[0]), vertical_right_pp=float(100*v[1]),
                vertical_gap_pp=float(100*(v[0]-v[1])),
                gap_spread_pp=float(gap_spread), vertical_spread_pp=float(vertical_spread),
                min_arc_deg=float(arc.min()), min_visible_ratio=float(visible.min()), size_ratio=ratio)


def rough_gap(predict, rgb, points):
    """정밀 측정에 실패한 사진의 대략적인 gap(%p). 큰 편위를 놓치지 않기 위한 확인용이며 측정값으로 쓰지 않는다.

    윤부 복원이 되지 않은 눈은 보이는 홍채의 가운데를 쓴다. 구석에 가린 홍채에서는 편위가 실제보다 작게 나온다.
    """
    gaps = []
    for view in VIEWS[:2]:
        pair = eye_matrices(points, view)
        contours = [mask_contour(q) for q in np.asarray(predict(np.stack([crop_eye(rgb, m) for m in pair])))[..., IRIS]]
        if any(c is None for c in contours):
            continue
        fits = fit_pair(contours)
        centers = [f['center'] if 'center' in f else (c.min(0)+c.max(0))/2 for f, c in zip(fits, contours)]
        u, _ = positions(points, [to_photo(c, m) for c, m in zip(centers, pair)])
        gaps.append(100*(u[0]-u[1]))
    return float(np.median(gaps)) if gaps else None


class Reference:
    """정위 대조군의 분포와 비교해 사시 의심 여부를 나눈다.

    대조군은 가림검사로 정위가 확인된 아이여야 하고 한 아이당 한 번만 센다. EED나 AI Hub 사진은
    사시 여부가 확인되지 않았으므로 넣으면 안 된다. 경계는 진단 기준이 아니며 별도 자료로 검증해야 한다.
    """
    MIN_CHILDREN = 5
    POPULATION_WEIGHT = 10   # 소아 집단의 퍼짐을 대조군 10명분 정보로 취급한다
    KEYS = ('gap_pp', 'vertical_gap_pp')

    def __init__(self, mean, half_width, children):
        self.mean, self.half_width, self.children = dict(mean), dict(half_width), int(children)

    @classmethod
    def fit(cls, measurements, children, population_sd=None, level=.95):
        """measurements는 measure_photo의 결과 목록, children은 각 사진의 아이 번호.

        대조군이 적으면 아이마다 얼마나 다른지를 알기 어렵다. population_sd에 많은 소아에서 구한
        표준편차를 넣으면 퍼짐만 빌려 쓰고, 정위의 중심은 대조군에서만 구한다.
        """
        from scipy.stats import t
        mean, half_width, count = {}, {}, {}
        for key, confidence in zip(cls.KEYS, ('confidence', 'vertical_confidence')):
            by_child = {}
            for m, child in zip(measurements, children):
                if m['status'] == 'ok' and m['confidence'] == 'good' and m[confidence] == 'good':
                    by_child.setdefault(child, []).append(m[key])
            n = count[key] = len(by_child)
            if n < cls.MIN_CHILDREN:
                continue
            x = np.array([np.median(v) for v in by_child.values()])
            variance, freedom = x.var(ddof=1), n-1
            if population_sd is not None:
                variance = (cls.POPULATION_WEIGHT*population_sd[key]**2+freedom*variance)/(cls.POPULATION_WEIGHT+freedom)
                freedom += cls.POPULATION_WEIGHT
            # 새 아이 한 명이 들어올 범위. 가로와 상하 두 번 비교하므로 바깥 확률을 반으로 나눈다
            mean[key] = float(x.mean())
            half_width[key] = float(t.ppf(1-(1-level)/4, freedom)*np.sqrt(variance*(1+1/n)))
        if 'gap_pp' not in mean:
            raise ValueError(f"신뢰도 good인 정위 대조군이 {count['gap_pp']}명입니다. 최소 {cls.MIN_CHILDREN}명이 필요합니다")
        return cls(mean, half_width, count['gap_pp'])

    def judge(self, m):
        if m['status'] != 'ok' or m['confidence'] != 'good':
            # 편위가 크면 홍채가 구석에 가려 측정이 실패하기 쉽다. 대략적인 값이라도 범위를 벗어나면 따로 알린다
            rough = m['gap_pp'] if m['status'] == 'ok' else m.get('rough_gap_pp')
            if rough is None or abs(rough-self.mean['gap_pp']) <= self.half_width['gap_pp']:
                return 'retake'
            return 'review_eso' if rough > self.mean['gap_pp'] else 'review_exo'
        found = []
        d = m['gap_pp']-self.mean['gap_pp']
        if abs(d) > self.half_width['gap_pp']:
            found.append('suspect_eso' if d > 0 else 'suspect_exo')
        if m['vertical_confidence'] == 'good' and 'vertical_gap_pp' in self.mean:
            if abs(m['vertical_gap_pp']-self.mean['vertical_gap_pp']) > self.half_width['vertical_gap_pp']:
                found.append('suspect_vertical')
        return ';'.join(found) or 'within_reference'


def change(now, before):
    """같은 아이의 기준 사진과 비교한 변화량(%p). 아이마다 다른 눈 모양의 영향이 줄어든다."""
    if any(m['status'] != 'ok' or m['confidence'] != 'good' for m in (now, before)):
        return dict(status='retake')
    result = dict(status='ok', gap_change_pp=now['gap_pp']-before['gap_pp'],
                  gap_noise_pp=float(np.hypot(now['gap_spread_pp'], before['gap_spread_pp'])))
    if now['vertical_confidence'] == before['vertical_confidence'] == 'good':
        result['vertical_change_pp'] = now['vertical_gap_pp']-before['vertical_gap_pp']
    return result
