"""눈꺼풀에 가린 윤부를 복원해 각막(홍채) 중심을 찾는 모듈.

분할 모델은 '보이는' 각막만 칠한다. 그 윤곽에는 진짜 윤부와 눈꺼풀이 자른 선이 섞여 있다.
눈꺼풀 선은 항상 원래 윤부의 안쪽에 있으므로, 좌우에 남은 윤부 곡선에 맞고 보이는 영역을
모두 감싸는 타원을 찾으면 가린 부분까지 복원된다. NumPy와 OpenCV만 사용한다.

윤부와 홍채 바깥 경계는 거의 같은 곡선이라 여기서 구한 중심을 홍채 중심으로도 쓴다.
동공 중심은 따로 구하지 않는다.
"""
import cv2
import numpy as np

CROP_W, CROP_H = 160, 128
FIELD = 1.5              # 잘라낼 너비 / 눈 너비
TOLERANCE = .03          # 윤부로 인정하는 거리 / 반지름
ASPECT = 1.08            # 거의 가리지 않은 EED 눈에서 본 윤부의 가로/세로 비율 중앙값
MIN_ARC = 25.            # 좌우 각각 보여야 하는 윤부 호의 최소 각도
MIN_VISIBLE = .35        # 복원한 윤부 넓이 중 보여야 하는 최소 비율


def eye_matrix(corner_a, corner_b, axis, width=None, zoom=1., shift=(0., 0.), flip=False):
    """원본 사진을 한쪽 눈 확대 영상으로 옮기는 변환. 두 눈을 잇는 축이 가로가 되도록 돌린다.

    width에 두 눈의 평균 너비를 넣으면 양쪽 배율이 같아진다. shift는 눈 너비 대비 이동량이다.
    """
    a, b, e = (np.asarray(v, dtype=float) for v in (corner_a, corner_b, axis))
    width = (b-a) @ e if width is None else width
    scale = zoom*CROP_W/(FIELD*width)
    linear = scale*np.array([e, [-e[1], e[0]]])
    if flip:
        linear[0] *= -1
    middle = (a+b)/2+width*(shift[0]*e+shift[1]*np.array([-e[1], e[0]]))
    return np.column_stack([linear, np.array([(CROP_W-1)/2, (CROP_H-1)/2])-linear @ middle])


def crop_eye(image, matrix):
    shrink = np.linalg.norm(matrix[0, :2])
    if shrink < .5:      # 크게 줄일 때 생기는 계단 무늬를 막는다
        k = int(1/shrink)
        small = cv2.resize(image, None, fx=1/k, fy=1/k, interpolation=cv2.INTER_AREA)
        fx, fy = image.shape[1]/small.shape[1], image.shape[0]/small.shape[0]
        m = matrix.copy()
        m[:, 0], m[:, 1] = matrix[:, 0]*fx, matrix[:, 1]*fy
        m[:, 2] = matrix[:, 2]+matrix[:, :2] @ [(fx-1)/2, (fy-1)/2]
        image, matrix = small, m
    return cv2.warpAffine(image, matrix, (CROP_W, CROP_H), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)


def to_photo(point, matrix):
    return np.linalg.solve(matrix[:, :2], np.asarray(point)-matrix[:, 2])


def polygon_mask(polygon, matrix):
    p = np.asarray(polygon) @ matrix[:, :2].T+matrix[:, 2]
    mask = np.zeros((CROP_H, CROP_W), np.uint8)
    cv2.fillPoly(mask, [np.round(p*16).astype(np.int32)], 1, shift=4)
    return mask


def mask_contour(probability, threshold=.5):
    """확률 영상에서 가장 큰 덩어리의 윤곽을 소수점 좌표로 뽑는다."""
    big = cv2.resize(np.asarray(probability, np.float32), None, fx=4, fy=4, interpolation=cv2.INTER_LINEAR)
    found = cv2.findContours((big > threshold).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[-2]
    if not found:
        return None
    contour = max(found, key=cv2.contourArea)[:, 0].astype(float)
    return (contour+.5)/4-.5 if len(contour) >= 40 else None


def resample(contour, n=180):
    p = np.asarray(contour, dtype=float)
    q = np.vstack([p, p[:1]])
    length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    t = np.linspace(0, length[-1], n, endpoint=False)
    return np.column_stack([np.interp(t, length, q[:, i]) for i in (0, 1)])


def _circle(p):
    """세 점을 지나는 원들."""
    a, b, c = p[:, 0], p[:, 1], p[:, 2]
    u, v = b-a, c-a
    d = 2*(u[:, 0]*v[:, 1]-u[:, 1]*v[:, 0])
    ok = np.abs(d) > 1e-6
    d = np.where(ok, d, 1.)
    uu, vv = (u**2).sum(1), (v**2).sum(1)
    x = np.column_stack([v[:, 1]*uu-u[:, 1]*vv, u[:, 0]*vv-v[:, 0]*uu])/d[:, None]
    return a+x, np.linalg.norm(x, axis=1), ok


def fit_limbus(contour, seed=0, trials=1500, radius=None):
    """윤곽에서 윤부 타원을 복원한다. 좌표는 입력과 같고 x축이 두 눈을 잇는 축이어야 한다.

    radius를 주면 가로 반지름이 그 값에 가깝도록 맞춘다.
    """
    p = resample(contour)*[1, ASPECT]        # 윤부가 원에 가깝도록 세로를 늘려 계산한다
    width = np.ptp(p[:, 0])
    if not np.isfinite(width) or width <= 0:
        return dict(status='no_contour')
    # 좌우 끝쪽 점만 후보로 뽑는다. 위아래 가운데는 눈꺼풀일 가능성이 높다.
    middle = (p[:, 0].min()+p[:, 0].max())/2
    left, right = (np.flatnonzero(s*(p[:, 0]-middle) > .25*width) for s in (-1, 1))
    if len(left) < 5 or len(right) < 5:
        return dict(status='no_contour')
    rng = np.random.default_rng(seed)
    pick = np.column_stack([rng.choice(left, trials), rng.choice(right, trials),
                            rng.choice(np.r_[left, right], trials)])
    centers, radii, ok = _circle(p[pick])
    ok &= (radii > .47*width) & (radii < .60*width)   # 가장 넓은 곳이 조금 가린 경우까지
    if radius is not None:
        ok &= np.abs(np.log(np.maximum(radii, 1e-6)/radius)) < .06
    if not ok.any():
        return dict(status='no_circle')
    centers, radii = centers[ok], radii[ok]
    residual = np.linalg.norm(p[None]-centers[:, None], axis=2)/radii[:, None]-1
    side = np.where(p[:, 0] < middle, 0, 1)
    near = np.abs(residual) < TOLERANCE
    # 좌우 중 약한 쪽이 점수를 정한다. 원 밖으로 나간 점은 가림으로 설명할 수 없어 감점한다.
    score = (2*np.minimum((near & (side == 0)).sum(1), (near & (side == 1)).sum(1))
             + .5*near.sum(1)-3*(residual > TOLERANCE).sum(1))
    best = score.argmax()
    q = np.array([*centers[best], np.log(radii[best]), 0.])   # x, y, log 세로 반지름, log 가로/세로
    for _ in range(12):
        ry, rx = np.exp(q[2]), np.exp(q[2]+q[3])
        d = (p-q[:2])/[rx, ry]
        rho = np.maximum(np.linalg.norm(d, axis=1), 1e-6)
        r = rho-1
        w = 1/(1+(r/(.5*TOLERANCE))**2)*(np.abs(r) < 1.5*TOLERANCE)
        J = np.column_stack([-d[:, 0]/rx/rho, -d[:, 1]/ry/rho, -rho, -d[:, 0]**2/rho])
        # 옆을 볼 때 가로가 조금 좁아지는 정도만 허용한다 (사전분포 표준편차 4%)
        A = J.T @ (w[:, None]*J)
        g = J.T @ (w*r)
        weight = (.4*TOLERANCE/.04)**2
        A[3, 3] += weight
        g[3] += weight*q[3]
        if radius is not None:       # 양쪽 윤부 크기는 거의 같다 (표준편차 2%)
            weight = (.4*TOLERANCE/.02)**2*4
            gap = q[2]+q[3]-np.log(radius)
            A[2:, 2:] += weight
            g[2:] += weight*gap
        step = np.linalg.solve(A+1e-9*np.eye(4), g)
        q -= step
        if np.abs(step[:2]).max() < 1e-3:
            break
    ry, rx = np.exp(q[2]), np.exp(q[2]+q[3])
    d = (p-q[:2])/[rx, ry]
    r = np.linalg.norm(d, axis=1)-1
    inlier = np.abs(r) < TOLERANCE
    angle = np.degrees(np.arctan2(d[:, 1], d[:, 0])) % 360
    bins = np.unique((angle[inlier]//5).astype(int))*5+2.5
    arcs = [5.*np.sum(np.cos(np.radians(bins))*s > 0) for s in (-1, 1)]
    area = cv2.contourArea(p.astype(np.float32))/(np.pi*rx*ry)
    status = 'ok'
    if min(arcs) < MIN_ARC or abs(np.log(rx/ry)) > .14:
        status = 'little_limbus'
    elif area < MIN_VISIBLE:
        status = 'mostly_covered'
    return dict(status=status, center=[float(q[0]), float(q[1]/ASPECT)], radii=[float(rx), float(ry/ASPECT)],
                arc_left_deg=arcs[0], arc_right_deg=arcs[1], visible_ratio=float(min(area, 1.)),
                residual=float(np.sqrt(np.mean(r[inlier]**2))) if inlier.any() else None)


def fit_pair(contours):
    """두 눈의 윤부를 함께 복원한다. 한쪽이 더 가려졌으면 다른 눈의 크기를 빌린다.

    contours의 두 좌표계는 배율이 같아야 한다.
    """
    first = [dict(status='no_contour') if c is None else fit_limbus(c) for c in contours]
    if any('radii' not in f for f in first):
        return first
    rx = np.log([f['radii'][0] for f in first])
    trust = np.array([min(f['arc_left_deg'], f['arc_right_deg']) for f in first])+1.
    shared = float(np.exp((rx*trust).sum()/trust.sum()))
    joint = [fit_limbus(c, radius=shared) for c in contours]
    if any('radii' not in f for f in joint):
        return [dict(f, status='size_mismatch') for f in first]
    for f, single in zip(joint, first):
        f['single_radius'] = single['radii'][0]
    return joint
