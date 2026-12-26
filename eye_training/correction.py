"""좌표 보정 모듈.

1. 자르기와 좌표 변환: 확대·이동한 입력의 좌표를 원본 사진 좌표로 되돌린다.
2. 여러 입력의 합의: 8개 변환의 중앙값, 224 모델과 448 모델 두 개의 일치 확인.
3. 눈구석 재검출(CornerCorrector): 눈구석 주변만 다시 확대해 위치를 옮긴다.
4. 임상 기준 맞춤(InnerCornerAdapter): 검수한 환자 사진의 안쪽 눈구석 위치에 맞춘다.

NumPy와 OpenCV만 사용한다. 신경망은 predict(images) -> (points, peaks) 함수로 받는다.
"""
import cv2
import numpy as np

from distance import CORNERS, check_points, eye_axis, relative_positions

W, H = 224, 96


# ---------- 자르기와 좌표 변환 ----------

def transform(points, matrix):
    return np.asarray(points) @ matrix[:, :2].T + matrix[:, 2]


def scale_points(points, factor):
    """픽셀 중심 기준을 유지하며 해상도만 바꾼다."""
    return (points+.5)*factor-.5


def warp_crop(gray, matrix, factor=1):
    if factor not in (1, 2):
        raise ValueError('factor는 1(224x96) 또는 2(448x192)입니다')
    m = matrix
    if factor == 2:
        m = matrix*2
        m[:, 2] += .5
    patch = cv2.warpAffine(gray, m, (factor*W, factor*H), flags=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REPLICATE)
    return patch, m


def image_crop(gray, center, width, factor=1):
    scale = W/width
    m = np.array([[scale, 0, (W-1)/2 - scale*center[0]],
                  [0, scale, (H-1)/2 - scale*center[1]]], np.float32)
    return warp_crop(gray, m, factor)


# ---------- 여러 입력의 합의 ----------

def locate(predict, gray, window=None, factor=1):
    """크기·상하 위치 4가지와 좌우 반전, 모두 8개 입력에서 얻은 좌표의 중앙값."""
    h, w = gray.shape
    cx, cy, span = window if window is not None else ((w-1)/2, (h-1)/2, w)
    views, inverses = [], []
    for zoom, offset in [(1., 0), (1.12, 0), (1.04, -.052), (1.04, .052)]:
        patch, m = image_crop(gray, [cx, cy+span*offset], span*zoom, factor)
        views.extend([patch, patch[:, ::-1]])
        inverses.append(cv2.invertAffineTransform(m))
    xy, peaks = predict(np.array(views))
    xy = xy.copy()
    xy[1::2] = xy[1::2, ::-1].copy()
    xy[1::2, :, 0] = factor*W-1-xy[1::2, :, 0]
    xy = np.stack([transform(p, inverses[i//2]) for i, p in enumerate(xy)])
    points = np.median(xy, axis=0)
    widths = np.linalg.norm(points[[3, 7]]-points[[0, 4]], axis=1)
    spread = np.linalg.norm(xy-points, axis=2)/np.maximum(np.repeat(widths, 4), 1.)
    spread = float(np.quantile(spread, .90))
    peak = float(np.median(peaks.min(axis=1)))
    # 재확인 표시일 뿐 임상 기준이 아니다.
    status = check_points(points)
    if np.any(points < 0) or np.any(points > [w-1, h-1]):
        status = 'outside'
    if not status and (points[7, 0]-points[0, 0])/w < .35:
        status = 'framing'
    if not status and spread > .12:
        status = 'unstable'
    if not status and peak < .20:
        status = 'weak_peak'
    return points, dict(status=status or 'candidate', spread90=spread, min_peak=peak)


def eye_window(points, photo_width):
    """448 모델에 넣을 눈 주변 범위 (중심 x, 중심 y, 너비)."""
    x, y = points[CORNERS].mean(axis=0)
    span = np.linalg.norm(points[7]-points[0])
    return float(x), float(y), float(np.clip(span/.75, .5*photo_width, 1.12*photo_width))


def agree(a, b, point_limit=.15, u_limit=.08):
    widths = np.linalg.norm(a[[3, 7]]-a[[0, 4]], axis=1)
    gap = np.linalg.norm(a-b, axis=1)/np.repeat(widths, 4)
    du = np.abs(relative_positions(a)-relative_positions(b))
    return bool(gap.max() <= point_limit and du.max() <= u_limit)


def _with_corners(points, info):
    """홍채가 눈구석에 닿으면 점 순서 검사에서 탈락한다. 큰 편위일 수 있으므로 눈구석 순서만 맞으면 좌표를 남긴다."""
    if info['status'] == 'point_order' and np.all(np.diff(points[CORNERS, 0]) > 0):
        info = dict(info, rough_points=points)
    return info


def detect(coarse, details, gray, corrector=None):
    """224로 눈 위치를 잡고 448 모델 두 개로 다시 찾은 뒤 눈구석을 보정한다.

    기존 refine.verify()의 첫 시도와 같은 규칙이다. 눈 위치를 못 찾았을 때
    사진 곳곳을 다시 탐색하는 기능은 앱(eye_position/refine.py)에만 있다.
    """
    first, q = locate(coarse, gray)
    if q['status'] != 'candidate':
        return None, _with_corners(first, q)
    window = eye_window(first, gray.shape[1])
    points, fine = locate(details[0], gray, window, 2)
    if fine['status'] != 'candidate':
        if q['min_peak'] < .4 or q['spread90'] > .07:
            return None, _with_corners(points, fine)
        points, method = first, 'coarse'
    else:
        if not agree(first, points):
            return None, dict(fine, status='model_disagreement')
        other, second = locate(details[1], gray, window, 2)
        method = 'refined'
        if second['status'] == 'candidate':
            if not agree(points, other):
                return None, dict(fine, status='model_disagreement')
            points, method = (points+other)*.5, 'fusion'
        problem = check_points(points)
        if problem:
            return None, _with_corners(points, dict(fine, status=problem))
        if not agree(first, points):
            return None, dict(fine, status='model_disagreement')
    info = dict(status='candidate', method=method, corrected=False)
    if corrector is not None:
        points, info['corrected'] = corrector(gray, points)
    return points, info


# ---------- 눈구석 재검출 ----------

PATCH, CELL, BINS = 48, 8, 9
_row, _col = np.mgrid[:PATCH, :PATCH]
_CELL_ID = (_row//CELL)*(PATCH//CELL) + _col//CELL


def _gradients(patch):
    """기울기 방향 분포(HOG). OpenCV 버전에 따라 결과가 달라지지 않도록 직접 계산한다."""
    f = patch.astype(np.float32)
    gx, gy = np.zeros_like(f), np.zeros_like(f)
    gx[:, 1:-1] = f[:, 2:]-f[:, :-2]
    gy[1:-1] = f[2:]-f[:-2]
    magnitude = np.hypot(gx, gy)
    angle = np.mod(np.arctan2(gy, gx), np.pi)*BINS/np.pi-.5
    low = np.floor(angle).astype(int)
    t = angle-low
    n = PATCH//CELL
    hist = sum(np.bincount((_CELL_ID*BINS+b % BINS).ravel(), (magnitude*w).ravel(), n*n*BINS)
               for b, w in ((low, 1-t), (low+1, t))).reshape(n, n, BINS)
    block = np.concatenate([hist[:-1, :-1], hist[1:, :-1], hist[:-1, 1:], hist[1:, 1:]], -1)
    block = np.minimum(block/np.sqrt((block**2).sum(-1, keepdims=True)+1000.), .2)
    block = block/np.sqrt((block**2).sum(-1, keepdims=True)+1e-3)
    return block.astype(np.float32).ravel()


def _pyramid(gray):
    levels = [gray]
    while len(levels) < 5 and min(levels[-1].shape) >= 32:
        levels.append(cv2.resize(levels[-1], None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA))
    return levels


def _corner_frames(points):
    """눈구석마다 (위치, 눈 안쪽 방향, 아래 방향, 눈 너비, 종류). 네 곳을 같은 모양으로 맞춘다."""
    p = np.asarray(points, dtype=float)
    axis = eye_axis(p)
    down = np.array([-axis[1], axis[0]])
    frames = []
    for a, b, kinds in ((0, 3, ('outer', 'inner')), (4, 7, ('inner', 'outer'))):
        width = np.linalg.norm(p[b]-p[a])
        frames.append((p[a], axis, down, width, kinds[0]))
        frames.append((p[b], -axis, down, width, kinds[1]))
    return frames


class CornerCorrector:
    """눈구석 주변 세 가지 크기의 확대 영상에서 이동량을 추정하는 능형회귀.

    정답 눈구석을 일부러 흔든 뒤 원래 위치로 되돌리는 이동량을 학습한다.
    """
    VIEWS = (.12, .25, .5)                                  # 확대 범위의 절반 / 눈 너비
    JITTER = dict(outer=(.045, .025), inner=(.022, .026))   # EED 검증군에서 본 448 모델 오차의 표준편차
    MAX_SHIFT = .12                                         # 눈 너비 대비. 넘으면 보정하지 않는다

    def __init__(self, parameters):
        self.parameters = parameters

    @classmethod
    def _features(cls, levels, corner, inward, down, width):
        parts = []
        for half in cls.VIEWS:
            step = 2*half*width/PATCH
            k = 0
            while k+1 < len(levels) and step/2**(k+1) >= .8:
                k += 1
            f = 2**k
            s = step/f
            origin = (corner+.5)/f-.5-(inward+down)*s*(PATCH-1)/2
            m = np.column_stack([inward*s, down*s, origin])
            patch = cv2.warpAffine(levels[k], m, (PATCH, PATCH), borderMode=cv2.BORDER_REPLICATE,
                                   flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
            small = cv2.resize(patch, (12, 12), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
            parts += [_gradients(patch), .1*(small-small.mean())/(small.std()+5)]
        return np.concatenate(parts)

    @classmethod
    def fit(cls, photos, points, repeats=8, ridge=1e-2, seed=117):
        """photos는 원본 흑백 사진, points는 원본 좌표의 8점. 학습 대상자만 넣어야 한다."""
        rng = np.random.default_rng(seed)
        x, y = (dict(outer=[], inner=[]) for _ in range(2))
        for gray, truth in zip(photos, points):
            levels = _pyramid(gray)
            truth = np.asarray(truth, dtype=float)
            for _ in range(repeats):
                start = truth.copy()
                for i, (c, inward, down, width, kind) in zip(CORNERS, _corner_frames(truth)):
                    dx, dy = rng.normal(0, cls.JITTER[kind])
                    start[i] = c+(dx*inward+dy*down)*width
                for i, (c, inward, down, width, kind) in zip(CORNERS, _corner_frames(start)):
                    x[kind].append(cls._features(levels, c, inward, down, width))
                    d = (truth[i]-c)/width
                    y[kind].append([d @ inward, d @ down])
        parameters = {}
        for kind in x:
            a, b = np.array(x[kind], np.float32), np.array(y[kind])
            mean, bias = a.mean(0), b.mean(0)
            a -= mean
            gram = (a.T @ a).astype(np.float64)
            gram[np.diag_indices_from(gram)] += ridge*len(a)
            weight = np.linalg.solve(gram, a.T @ (b-bias))
            parameters.update({kind+'_mean': mean, kind+'_bias': bias, kind+'_weight': weight})
        return cls(parameters)

    def __call__(self, gray, points):
        """보정한 8점과 보정 적용 여부. 각막 점은 그대로 둔다."""
        points = np.asarray(points, dtype=float)
        levels = _pyramid(gray)
        result = points.copy()
        for i, (c, inward, down, width, kind) in zip(CORNERS, _corner_frames(points)):
            q = self.parameters
            f = self._features(levels, c, inward, down, width)
            dx, dy = (f-q[kind+'_mean']) @ q[kind+'_weight'] + q[kind+'_bias']
            if np.hypot(dx, dy) > self.MAX_SHIFT:
                return points, False
            result[i] = c+(dx*inward+dy*down)*width
        h, w = gray.shape
        if check_points(result) or np.any(result < 0) or np.any(result > [w-1, h-1]):
            return points, False
        return result, True

    def save(self, path):
        np.savez(path, **self.parameters)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as f:
            return cls({k: f[k] for k in f.files})


# ---------- 임상 기준 맞춤 ----------

class InnerCornerAdapter:
    """안쪽 눈구석을 검수한 환자 사진과 같은 기준으로 옮긴다. 바깥쪽 눈구석은 바꾸지 않는다.

    EED 주석자와 임상 검수자는 안쪽 눈구석을 서로 다른 곳에 찍을 수 있다. 그래서 EED 사진에는
    쓰지 않으며, 환자와 정위 대조군에는 반드시 똑같이 적용해야 두 집단을 비교할 수 있다.
    """
    REPEATS, JITTER, RIDGE, MAX_SHIFT = 12, .03, .03, .20

    def __init__(self, mean, bias, weight):
        self.mean, self.bias, self.weight = mean, bias, weight

    @staticmethod
    def _inner(points):
        return [(i, f[:4]) for i, f in zip(CORNERS, _corner_frames(points)) if f[4] == 'inner']

    @classmethod
    def fit(cls, photos, detected, points, children, seed=117):
        """detected는 모델이 찾은 8점, points는 검수한 8점. 아이마다 같은 비중으로 학습한다."""
        rng = np.random.default_rng(seed)
        x, y, owner = [], [], []
        for gray, found, truth, child in zip(photos, detected, points, children):
            levels = _pyramid(gray)
            found, truth = np.asarray(found, dtype=float), np.asarray(truth, dtype=float)
            for r in range(cls.REPEATS):   # 절반은 모델 위치, 절반은 정답 근처에서 시작한다
                start = found.copy()
                for i, (c, inward, down, width) in cls._inner(found):
                    dx, dy = rng.normal(0, cls.JITTER, 2)*width
                    start[i] = (truth[i] if r % 2 else c)+dx*inward+dy*down
                for i, (c, inward, down, width) in cls._inner(start):
                    d = (truth[i]-c)/width
                    x.append(CornerCorrector._features(levels, c, inward, down, width))
                    y.append([d @ inward, d @ down])
                    owner.append(child)
        x, y, owner = np.array(x, np.float64), np.array(y), np.array(owner)
        w = np.array([1/np.sum(owner == c) for c in owner])
        w /= w.sum()
        mean, bias, root = w @ x, w @ y, np.sqrt(w)[:, None]
        a, b = (x-mean)*root, (y-bias)*root
        return cls(mean, bias, a.T @ np.linalg.solve(a @ a.T+cls.RIDGE*np.eye(len(a)), b))

    def __call__(self, gray, points):
        """옮긴 8점과 적용 여부."""
        points = np.asarray(points, dtype=float)
        levels, result = _pyramid(gray), points.copy()
        for i, (c, inward, down, width) in self._inner(points):
            dx, dy = (CornerCorrector._features(levels, c, inward, down, width)-self.mean) @ self.weight+self.bias
            if np.hypot(dx, dy) > self.MAX_SHIFT:
                return points, False
            result[i] = c+(dx*inward+dy*down)*width
        h, w = gray.shape
        if relative_positions(result) is None or np.any(result < 0) or np.any(result > [w-1, h-1]):
            return points, False
        return result, True
