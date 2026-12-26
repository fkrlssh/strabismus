"""Coordinates are in viewer order, never patient laterality."""
import cv2
import numpy as np

W, H, STRIDE = 224, 96, 4
NAMES = ("left_outer", "left_iris_left", "left_iris_right", "left_inner",
         "right_inner", "right_iris_left", "right_iris_right", "right_outer")


def transform(points, matrix):
    return np.asarray(points) @ matrix[:, :2].T + matrix[:, 2]


def warp_crop(gray, matrix, factor=1):
    if factor not in (1,2):
        raise ValueError('Only native or doubled input resolution is supported')
    m = matrix
    if factor==2:
        m = matrix*2
        m[:,2] += .5
    patch = cv2.warpAffine(gray, m, (factor*W,factor*H), flags=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REPLICATE)
    return patch, m


def image_crop(gray, center, width, factor=1):
    scale = W / width
    m = np.array([[scale, 0, (W-1)/2 - scale*center[0]],
                  [0, scale, (H-1)/2 - scale*center[1]]], np.float32)
    return warp_crop(gray,m,factor)


def iris_centers(pts):
    return (pts[..., [1, 5], :] + pts[..., [2, 6], :]) * 0.5


def relative_positions(pts):
    """Project on the line between canthal midpoints, as in eye_landmarks.html."""
    a, b = pts[[0,4]], pts[[3,7]]
    mid = 0.5 * (a + b)
    axis = mid[1] - mid[0]
    x = pts @ axis
    if axis[0] <= 0 or not np.all(np.diff(x) > 0):
        return None
    widths = (b - a) @ axis
    return ((iris_centers(pts) - a) @ axis) / widths


def check_points(pts):
    if pts.shape != (8,2) or not np.isfinite(pts).all():
        return "invalid"
    if relative_positions(pts) is None:
        return "point_order"
    widths = np.linalg.norm(pts[[3,7]] - pts[[0,4]],axis=-1)
    diam = np.linalg.norm(pts[[2,6]] - pts[[1,5]],axis=-1)
    if np.any((diam/widths < .18) | (diam/widths > .81)):
        return "iris_size"
    if widths.min()/widths.max() < .52:
        return "eye_width"
    return ""


def decode(heatmaps):
    """Subpixel centroid of the local peak. Peak values are not probabilities."""
    n,h,w,c = heatmaps.shape
    flat = heatmaps.transpose(0,3,1,2).reshape(n*c, h*w)
    idx = flat.argmax(axis=1)
    yy,xx = np.divmod(idx,w)
    dy,dx = np.mgrid[-2:3,-2:3].reshape(2,-1)
    x,y = xx[:,None]+dx, yy[:,None]+dy
    keep = (x>=0)&(x<w)&(y>=0)&(y<h)
    weights = np.clip(flat[np.arange(n*c)[:,None],(y*w+x).clip(0,h*w-1)],0,1)**2 * keep
    total = np.maximum(weights.sum(axis=1),1e-9)
    coords = np.stack([(q*weights).sum(axis=1)/total for q in (x,y)],axis=-1)
    return ((coords.reshape(n,c,2)+.5)*STRIDE-.5).astype('float32'), flat.max(1).reshape(n,c)
