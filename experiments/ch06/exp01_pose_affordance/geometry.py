"""Project a teaching target into a camera image, then detect it from pixels alone."""

import cv2
import numpy as np

cv2.setNumThreads(1)
DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
PARAMS = cv2.aruco.DetectorParameters()
PARAMS.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
DETECTOR = cv2.aruco.ArucoDetector(DICT, PARAMS)
ANNOTATION = {"socket": "轴向对准后绕局部 Z 轴旋拧", "button": "沿法向按压，禁止旋拧"}
IDS = {"socket": (0, 1, 2, 3), "button": (4, 5, 6, 7)}
# Physical coordinates on a 140 mm square fiducial collar. x right, y down.
HALF = .07
BOARD = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], float)*HALF
CORNERS = np.stack([BOARD*(.032/(2*HALF)) + center*(.045/HALF) for center in BOARD])


def intrinsic(cfg):
    w, h = cfg["image_width"], cfg["image_height"]
    f = cfg["focal_mm"]*w/cfg["aperture_mm"]
    return np.array([[f, 0, (w-1)/2], [0, f, (h-1)/2], [0, 0, 1.]], float)


def texture(kind):
    board = np.full((700, 700), 240, np.uint8)
    for code, corners in zip(IDS[kind], CORNERS):
        x, y = np.rint((corners[0, :2]+HALF)*5000).astype(int)
        board[y:y+160, x:x+160] = cv2.aruco.generateImageMarker(DICT, code, 160)
    rings = [(130, 77), (120, 178), (100, 44), (83, 135), (77, 25), (18, 148)]
    if kind == "button":
        rings = [(130, 44), (116, 170), (96, 102)]
    for radius, level in rings:
        cv2.circle(board, (350, 350), radius, level, -1)
    return board


def project(points, r, t, K):
    return cv2.projectPoints(points, r, t, K, None)[0].reshape(-1, 2)


def observe(kind, K, cfg, r, t, occlusion, noise):
    points = project(BOARD, r, t, K)
    src = np.float32([[0, 0], [699, 0], [699, 699], [0, 699]])
    H = cv2.getPerspectiveTransform(src, np.float32(points))
    shape = cfg["image_width"], cfg["image_height"]
    image = cv2.warpPerspective(texture(kind), H, shape, borderValue=112)
    if occlusion:
        top = points[:, 1].min()
        end = round(top + occlusion*np.ptp(points[:, 1]))
        image[max(0, int(top)-5):end, :] = 75
    image = cv2.GaussianBlur(image, (3, 3), .5)
    return np.clip(image.astype(float) + noise, 0, 255).astype("uint8")


def infer(image, K, cfg):
    """Estimate both pose and class. Input does not contain the rendering pose."""
    corners, codes, _ = DETECTOR.detectMarkers(image)
    overlay = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    result = dict(predicted="unknown", markers=0, rms_px=None, confidence=0.,
                  accepted=False, affordance="等待重新观测")
    if codes is None:
        return result, overlay, None
    observed = {int(i): c.reshape(4, 2).astype(float) for i, c in zip(codes.ravel(), corners)}
    groups = [(label, [i for i in ids if i in observed]) for label, ids in IDS.items()]
    kind, valid = max(groups, key=lambda item: len(item[1]))
    result["markers"] = len(valid)
    if not valid or len(valid) != len(observed) or len(observed) != len(codes):
        return result, overlay, None
    for i in valid:
        cv2.polylines(overlay, [np.int32(observed[i])], True, (0, 185, 170), 2)
    result["predicted"] = kind
    xyz = np.vstack([CORNERS[IDS[kind].index(i)] for i in valid])
    uv = np.vstack([observed[i] for i in valid])
    ok, r, t = cv2.solvePnP(xyz, uv, K, None, flags=cv2.SOLVEPNP_IPPE)
    if not ok or t[2, 0] <= 0:
        return result, overlay, None
    r, t = cv2.solvePnPRefineLM(xyz, uv, K, None, r, t)
    residuals = project(xyz, r, t, K) - uv
    rms = float(np.sqrt(np.mean(np.sum(residuals**2, axis=1))))
    score = len(valid)/4 * np.exp(-.5*(rms/cfg["reprojection_scale_px"])**2)
    result.update(confidence=score, rms_px=rms)
    if len(valid) >= 2 and score >= cfg["min_score"] and t[2, 0] > 0:
        result.update(accepted=True, affordance=ANNOTATION[kind])
        axes = project(np.vstack([np.zeros(3), np.eye(3)*.03]), r, t, K)
        for pt, color in zip(axes[1:], [(203, 43, 18), (18, 177, 40), (54, 107, 244)]):
            cv2.arrowedLine(overlay, tuple(np.int32(axes[0])), tuple(np.int32(pt)), color, 2)
    return result, overlay, (r.ravel(), t.ravel())
