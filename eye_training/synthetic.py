"""편위를 아는 가상의 소아 양안 이미지를 생성하는 모듈.

실제 사람의 사진은 쓰지 않는다. 안구를 3차원 구로 두고 두 눈의 회전을 정한 뒤 카메라에 비친 모습을
그린다. 편위가 0이면 두 눈이 모두 카메라를 본다. 각막 반사광은 그리지 않는다.

눈 모양의 평균과 퍼짐은 EED-Astig 주석에서 잰 값에 맞췄다. 그래서 생성 이미지로는 '프로그램이 아는
편위를 제대로 재는가'만 확인할 수 있다. 정위 아이의 실제 평균은 알 수 없으므로 정위 대조군
(dataset/controls)이나 학습 자료에 넣으면 안 된다. 길이 단위는 mm, z는 카메라 쪽이 +다.
"""
import cv2
import numpy as np

BALL = 11.3          # 안구 반지름



def person(rng):
    """한 사람의 눈 모양과 색. 같은 사람으로 편위만 다른 사진을 여러 장 만들 수 있다."""
    skin = np.array([205, 160, 132.])*rng.uniform(.72, 1.12)+rng.normal(0, 3, 3)
    return dict(
        iris=rng.normal(5.7, .18), width=rng.normal(19.6, 1.1), inner=rng.normal(33., 2.),
        # 눈구석 중점에서 안구 중심까지. 코 쪽이 +. 두 눈이 독립이라 아이마다 gap이 달라진다
        offset=rng.normal(1.74, .85, 2), height=rng.normal(2.1, .5)+rng.normal(0, .12, 2),
        kappa=rng.normal(-3., 1., 2),                 # 시선보다 각막이 바깥을 향하는 각도(도)
        tilt=rng.normal(.14, .04), upper=rng.normal(.265, .035), lower=rng.normal(.13, .02),
        lid=rng.normal(0, .015, (2, 2)), peak=rng.uniform(.85, 1.1), epicanthus=rng.uniform(.0, .05),
        distance=rng.uniform(300, 500), pixels=rng.uniform(1700, 2300), roll=rng.normal(0, 1.5),
        skin=skin.clip(50, 245), color=np.array([72, 48, 34.])*rng.uniform(.6, 1.35), pupil=rng.uniform(.33, .5),
        light=rng.uniform(-.12, .12, 2), noise=rng.uniform(1., 3.5), blur=rng.uniform(.8, 2.), seed=int(rng.integers(2**31)))


def smooth_noise(rng, shape, size):
    small = rng.normal(0, 1, (max(2, int(shape[0]/size)+2), max(2, int(shape[1]/size)+2))).astype(np.float32)
    return cv2.resize(small, (shape[1], shape[0]), interpolation=cv2.INTER_CUBIC)


def _blend(image, color, alpha):
    a = np.clip(alpha, 0, 1).astype(np.float32)[..., None]
    return image*(1-a)+np.asarray(color, np.float32)*a


def _gaze(center, camera, outward, deviation):
    """안구가 향하는 방향. outward는 귀 쪽 가로 부호, deviation은 코 쪽이 +인 각도(도)."""
    d = camera-center
    yaw = np.arctan2(d[0], d[2])+np.radians(-outward*deviation)
    pitch = np.arcsin(d[1]/np.linalg.norm(d))
    return np.array([np.sin(yaw)*np.cos(pitch), np.sin(pitch), np.cos(yaw)*np.cos(pitch)])


def _eye(image, rng, p, side, deviation, camera, scale, middle):
    """한쪽 눈을 그리고 (바깥, 안쪽) 눈구석, 보이는 각막 윤곽, 각막 중심을 돌려준다. side는 -1 왼쪽, 1 오른쪽."""
    i = 0 if side < 0 else 1
    flat = lambda q: np.asarray(q)[..., :2]*(camera[2]/(camera[2]-np.asarray(q)[..., 2:3]))*[1, 1]
    pixel = lambda q: flat(q)*scale+middle
    inner = np.array([side*p['inner']/2, 0, -3.])
    outer = np.array([side*(p['inner']/2+p['width']), -p['tilt']*p['width'], -7.])
    center = np.array([side*(p['inner']/2+p['width']/2-p['offset'][i]),
                       -p['tilt']*p['width']/2-p['height'][i], -10.2])
    direction = _gaze(center, camera, side, deviation+p['kappa'][i])
    depth = np.sqrt(BALL**2-p['iris']**2)
    u = np.cross([0, 1., 0], direction)
    u /= np.linalg.norm(u)
    v = np.cross(direction, u)
    turn = np.linspace(0, 2*np.pi, 181)[:-1, None]
    limbus = pixel(center+depth*direction+p['iris']*(np.cos(turn)*u+np.sin(turn)*v))

    a, b = pixel(inner), pixel(outer)
    w = np.linalg.norm(b-a)
    t = np.linspace(0, 1, 160)
    arch = np.sin(np.pi*t**p['peak'])**.75
    along = a+(b-a)*t[:, None]
    normal = np.array([0, 1.])
    top = along-normal*((p['upper']+p['lid'][i, 0])*w*arch)[:, None]
    bottom = along+normal*((p['lower']+p['lid'][i, 1])*w*np.sin(np.pi*t**.8)**.85)[:, None]
    ring = np.r_[top, bottom[::-1]]

    x0, y0 = np.floor(np.minimum(a, b)-[.45*w, .8*w]).astype(int)
    x1, y1 = np.ceil(np.maximum(a, b)+[.45*w, .7*w]).astype(int)
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, image.shape[1]), min(y1, image.shape[0])
    view = image[y0:y1, x0:x1]
    shape = view.shape[:2]
    shift = np.array([x0, y0])
    fill = lambda q: cv2.fillPoly(np.zeros(shape, np.uint8), [np.round((q-shift)*16).astype(np.int32)], 1,
                                  lineType=cv2.LINE_AA, shift=4)
    line = lambda q, thick: cv2.polylines(np.zeros(shape, np.uint8), [np.round((q-shift)*16).astype(np.int32)], False,
                                          255, max(1, int(round(thick))), cv2.LINE_AA, 4).astype(np.float32)/255
    soft = lambda m, k: cv2.GaussianBlur(np.asarray(m, np.float32), (0, 0), max(.5, k*w))

    # 눈꺼풀 피부: 쌍꺼풀 주름, 눈 밑 그늘
    crease = line(top-normal*(.085*w*np.sin(np.pi*t)**.5)[:, None]-[0, .015*w], .012*w)
    view = _blend(view, p['skin']*.62, .55*soft(crease, .010))
    view = _blend(view, p['skin']*.72, .35*soft(line(bottom+[0, .08*w], .02*w), .03))

    # 카메라에서 나간 빛이 안구 표면과 만나는 점
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float64)
    ray = np.stack([(xx-middle[0])/scale, (yy-middle[1])/scale, np.full(shape, -camera[2])], -1)
    ray /= np.linalg.norm(ray, axis=-1, keepdims=True)
    oc = camera-center
    k = ray @ oc
    hit = np.sqrt(np.maximum(k**2-(oc @ oc-BALL**2), 0))
    point = (oc+(-k-hit)[..., None]*ray)/BALL
    ahead = point @ direction
    r = np.sqrt(np.maximum(1-ahead**2, 0))*BALL/p['iris']
    r[ahead < 0] = 9.
    angle = np.arctan2(point @ v, point @ u)
    white = np.array([226, 216, 208.])*(.80+.20*point[..., 2:3].clip(0, 1)**.7)
    white = white-smooth_noise(rng, shape, .05*w)[..., None]*[2, 4, 4]
    fiber = np.interp(angle, np.linspace(-np.pi, np.pi, 220), rng.normal(0, 1, 220))
    iris = p['color']*(1+.16*fiber[..., None]*(r[..., None] > p['pupil']))*(1.18-.45*r[..., None].clip(0, 1)**4)
    iris = np.where((r < p['pupil'])[..., None], [14., 11, 10], iris)
    edge = np.clip((1-r)*p['iris']*scale/(.022*w)+.5, 0, 1)
    eye = white*(1-edge[..., None])+iris*edge[..., None]
    # 안쪽 눈구석의 눈물언덕
    pink = np.exp(-(((xx-a[0])*side/(.075*w))**2+((yy-a[1]+.01*w)/(.05*w))**2))
    eye = _blend(eye, [196, 128, 118], .9*pink)
    # 위 눈꺼풀이 드리운 그늘
    lid = np.interp((xx-a[0])*side, (top[:, 0]-a[0])*side, top[:, 1])
    eye = eye*(1-.45*np.exp(-np.maximum(yy-lid, 0)/(.045*w)))[..., None]
    mask = cv2.GaussianBlur(fill(ring).astype(np.float32), (0, 0), .8)
    view = view*(1-mask[..., None])+eye*mask[..., None]

    # 눈꺼풀 가장자리와 속눈썹
    view = _blend(view, [48, 34, 30], .8*soft(line(top[4:-1], .022*w), .004))
    view = _blend(view, p['skin']*.75+[12, 0, 0], .6*soft(line(bottom[8:-4], .016*w), .006))
    lashes = np.zeros(shape, np.float32)
    for q in np.sort(rng.uniform(.12, .98, 55)):
        s = top[int(q*159)]
        lean = side*(q-.45)*.09*w+rng.normal(0, .008*w)
        size = rng.uniform(.03, .075)*w
        lashes = np.maximum(lashes, line(np.array([s, s+[lean*.4, size*.15], s+[lean, -size*.7]]), .006*w))
    view = _blend(view, [40, 28, 25], .8*lashes)
    image[y0:y1, x0:x1] = view

    # 정답 윤곽: 윤부 가운데 눈꺼풀에 가리지 않은 부분
    seen = cv2.intersectConvexConvex(cv2.convexHull(ring.astype(np.float32)), limbus.astype(np.float32))[1]
    m = np.zeros(image.shape[:2], np.uint8)
    whole = np.zeros_like(m)
    cv2.fillPoly(m, [np.round(ring).astype(np.int32)], 1)
    cv2.fillPoly(whole, [np.round(limbus).astype(np.int32)], 1)
    found = cv2.findContours(m & whole, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[-2]
    contour = max(found, key=cv2.contourArea)[:, 0].astype(float) if seen is not None and found else None
    return b, a, contour, limbus.mean(0)


def render(p, deviation_pd=0., eye=0):
    """양안 이미지 한 장. deviation_pd는 +가 내편위, -가 외편위. eye(0 왼쪽, 1 오른쪽)가 돌아간다.

    돌려주는 points는 8점(각막 네 점은 윤부의 좌우 끝), centers는 가려지기 전 각막 중심이다.
    """
    rng = np.random.default_rng(p['seed'])      # 같은 사람이면 피부와 홍채 무늬도 같다
    W, H = int(p['pixels']), int(p['pixels']*.28)
    size = (H, W)
    scale = .206*W/p['width']
    middle = np.array([W/2, H*.56])
    camera = np.array([0., 0., p['distance']])
    yy, xx = np.mgrid[:H, :W].astype(np.float32)
    x, y = (xx-W/2)/W, (yy-H/2)/W
    shade = 1+p['light'][0]*2*x+p['light'][1]*3*y+.02*smooth_noise(rng, size, W/9)+.012*smooth_noise(rng, size, W/220)
    shade += .10*np.exp(-(x/.05)**2)-.10*np.exp(-((np.abs(x)-.095)/.035)**2)*np.exp(-((y+.03)/.06)**2)   # 콧등과 눈 앞쪽 그늘
    shade -= .16*np.clip(np.abs(x)-.40, 0, 1)*4
    image = p['skin'].astype(np.float32)*shade[..., None]
    # 눈썹
    for side in (-1, 1):
        q = np.linspace(0, 1, 260)
        bx = W/2+side*W*(.075+.25*q)+rng.normal(0, 3, 260)
        by = H*(.13-.10*np.sin(np.pi*q*.8))+rng.normal(0, H*.018, 260)
        brow = np.zeros(size, np.uint8)
        for cx, cy in zip(bx, by):
            cv2.line(brow, (int(cx), int(cy)), (int(cx+side*W*.012), int(cy-H*.03)), 255, 2, cv2.LINE_AA)
        image = _blend(image, [58, 44, 38], .75*cv2.GaussianBlur(brow, (0, 0), 1.).astype(np.float32)/255)
    angles = [0., 0.]
    angles[eye] = np.degrees(np.arctan(deviation_pd/100))
    eyes = [_eye(image, rng, p, side, angle, camera, scale, middle) for side, angle in zip((-1, 1), angles)]
    points, polygons, centers = [], [], []
    for k, (outer, inner, contour, center) in enumerate(eyes):
        if contour is None or len(contour) < 20:
            raise ValueError('각막이 보이지 않습니다')
        lo, hi = contour[contour[:, 0].argmin()], contour[contour[:, 0].argmax()]
        points += [outer, lo, hi, inner] if k == 0 else [inner, lo, hi, outer]
        polygons.append(contour)
        centers.append(center)
    m = cv2.getRotationMatrix2D((W/2, H/2), p['roll'], 1.)
    image = cv2.warpAffine(image, m, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    image = cv2.GaussianBlur(image, (0, 0), p['blur'])
    image = image+cv2.GaussianBlur(rng.normal(0, 1, (*size, 3)).astype(np.float32), (0, 0), .7)*p['noise']*2
    turn = lambda q: np.asarray(q, dtype=float) @ m[:, :2].T+m[:, 2]
    return dict(image=image.clip(0, 255).round().astype(np.uint8), points=turn(points),
                polygons=[turn(q) for q in polygons], centers=turn(centers))
