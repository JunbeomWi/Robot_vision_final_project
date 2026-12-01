from __future__ import annotations

import platform
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

DEFAULT_REF_ID = 0
DEFAULT_OBJ_ID = 1
DEFAULT_TAG_SIZES = {0: 0.122, 1: 0.084}


## Camera
def open_camera(index: int = 0, width: int | None = None, height: int | None = None):
    system = platform.system()
    if system == "Windows":
        backend = cv2.CAP_DSHOW          # opens fast and honors resolution requests
    elif system == "Darwin":
        backend = cv2.CAP_AVFOUNDATION
    else:
        backend = cv2.CAP_V4L2
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        cap = cv2.VideoCapture(index)    # fall back to OpenCV's default backend
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera {index}. Try --camera 1, "
                         "and close other apps (Zoom, Teams, Camera) that use the webcam.")
    if width and height:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    ok, frame = cap.read()
    if not ok:
        raise SystemExit(f"Camera {index} opened but returned no frame.")
    h, w = frame.shape[:2]
    if width and height and (w, h) != (width, height):
        print(f"WARNING: asked for {width}x{height}, camera gives {w}x{h}.")
    return cap, (w, h)


## Calibration
def save_calibration(path, K, dist, image_size, rms, square_size_m):
    fs = cv2.FileStorage(str(path), cv2.FILE_STORAGE_WRITE)
    fs.write("image_width", int(image_size[0]))
    fs.write("image_height", int(image_size[1]))
    fs.write("camera_matrix", K)
    fs.write("dist_coeffs", dist)
    fs.write("rms_reprojection_error_px", float(rms))
    fs.write("square_size_m", float(square_size_m))
    fs.release()


def load_calibration(path):
    if not Path(path).exists():
        raise SystemExit(f"{path} not found. Run camera_calibration.py first.")
    fs = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
    K = fs.getNode("camera_matrix").mat()
    dist = fs.getNode("dist_coeffs").mat()
    size = (int(fs.getNode("image_width").real()), int(fs.getNode("image_height").real()))
    fs.release()
    return K, dist, size


## Detection
class TagDetector:

    def __init__(self):
        aruco = cv2.aruco
        if hasattr(aruco, "ArucoDetector"):
            dictionary = aruco.getPredefinedDictionary(aruco.DICT_APRILTAG_36h11)
            params = aruco.DetectorParameters()
            params.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX
            self._detector = aruco.ArucoDetector(dictionary, params)
            self._detect = self._detector.detectMarkers
        else:  # e.g. Ubuntu 24.04 apt python3-opencv 4.6
            dictionary = aruco.Dictionary_get(aruco.DICT_APRILTAG_36h11)
            params = aruco.DetectorParameters_create()
            params.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX
            self._detect = lambda img: aruco.detectMarkers(img, dictionary, parameters=params)

    def detect(self, gray):
        corners_list, ids, _ = self._detect(gray)
        if ids is None:
            return {}
        return {int(i): c.reshape(4, 2).astype(np.float32) for c, i in zip(corners_list, ids.ravel())}


def tag_corners_3d(size):
    s = size / 2.0
    return np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], dtype=np.float32)


def estimate_tag_pose_candidates(corners, size, K, dist):
    n, rvecs, tvecs, errs = cv2.solvePnPGeneric(tag_corners_3d(size), corners, K, dist,
                                                flags=cv2.SOLVEPNP_IPPE_SQUARE)
    out = []
    for rvec, tvec, err in zip(rvecs[:n], tvecs[:n], np.asarray(errs).ravel()[:n]):
        T = np.eye(4)
        T[:3, :3] = cv2.Rodrigues(rvec)[0]
        T[:3, 3] = np.asarray(tvec).ravel()
        if T[2, 3] > 0:                     # tag must be in front of the camera
            out.append((T, float(err)))
    return sorted(out, key=lambda c: c[1])


def estimate_tag_pose(corners, size, K, dist):
    cands = estimate_tag_pose_candidates(corners, size, K, dist)
    return cands[0] if cands else (None, None)


## Rotations
def rotmat_to_quat(R):
    m = R
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2
        w, x, y, z = 0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        w, x, y, z = (m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        w, x, y, z = (m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        w, x, y, z = (m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s
    q = np.array([x, y, z, w])
    q /= np.linalg.norm(q)
    return q if q[3] >= 0 else -q


def rotmat_to_rpy_deg(R):
    pitch = np.arcsin(-np.clip(R[2, 0], -1.0, 1.0))
    roll = np.arctan2(R[2, 1], R[2, 2])
    yaw = np.arctan2(R[1, 0], R[0, 0])
    return np.degrees([roll, pitch, yaw])


def rotation_angle_deg(R_a, R_b):
    c = (np.trace(R_a.T @ R_b) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def normal_angle_deg(R_a, R_b):
    return float(np.degrees(np.arccos(np.clip(R_a[:, 2] @ R_b[:, 2], -1.0, 1.0))))


## Estimator
@dataclass
class PoseResult:
    stamp: float                         # time the frame was captured (time.time())
    tags: dict = field(default_factory=dict)   # {id: (T_cam_tag, corners, reproj_err)}
    ref_visible: bool = False
    obj_visible: bool = False
    T_world_obj: np.ndarray | None = None      # None when the pose is not available

    @property
    def valid(self):
        return self.T_world_obj is not None

    @property
    def position(self):
        return self.T_world_obj[:3, 3]

    @property
    def quaternion(self):
        return rotmat_to_quat(self.T_world_obj[:3, :3])

    @property
    def rpy_deg(self):
        return rotmat_to_rpy_deg(self.T_world_obj[:3, :3])


class PoseEstimator:

    AMBIGUITY_RATIO = 4.0      # 2nd-best error / best error below this = ambiguous
    PRIOR_TIMEOUT_S = 0.5      # how long a previous orientation stays usable as a prior
    REF_HOLD_TIMEOUT_S = 1.0
    MAX_REPROJ_ERR_PX = 2.0

    def __init__(self, K, dist, tag_sizes=None, ref_id=DEFAULT_REF_ID, obj_id=DEFAULT_OBJ_ID,
                 obj_offset=(0.0, 0.0, 0.0), hold_ref=False):
        self.K, self.dist = K, dist
        self.tag_sizes = dict(tag_sizes or DEFAULT_TAG_SIZES)
        self.ref_id, self.obj_id = ref_id, obj_id
        self.T_tag_point = np.eye(4)
        self.T_tag_point[:3, 3] = obj_offset
        self.hold_ref = hold_ref
        self._last_T_cam_ref = None
        self._last_ref_stamp = None
        self._prev = {}            # tag_id -> (stamp, R_cam_tag) of the last accepted pose
        self.ambiguous_frames = 0
        self.detector = TagDetector()

    def _choose(self, tag_id, cands, stamp, R_prior_fallback):
        if len(cands) == 1 or cands[1][1] >= self.AMBIGUITY_RATIO * max(cands[0][1], 1e-3):
            return cands[0], True
        self.ambiguous_frames += 1
        prev = self._prev.get(tag_id)
        if prev is not None and stamp - prev[0] <= self.PRIOR_TIMEOUT_S:
            R_prior = prev[1]
        elif R_prior_fallback is not None:
            R_prior = R_prior_fallback
        else:
            return cands[0], False
        return min(cands[:2], key=lambda c: normal_angle_deg(c[0][:3, :3], R_prior)), False

    def process(self, frame, stamp):
        gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        result = PoseResult(stamp=stamp)
        detections = {i: c for i, c in self.detector.detect(gray).items() if i in self.tag_sizes}
        # Reference tag first, so it can serve as the orientation prior for the object tag.
        order = sorted(detections, key=lambda i: i != self.ref_id)
        for tag_id in order:
            cands = estimate_tag_pose_candidates(detections[tag_id], self.tag_sizes[tag_id],
                                                 self.K, self.dist)
            if not cands:
                continue
            fallback = (result.tags[self.ref_id][0][:3, :3]
                        if tag_id != self.ref_id and self.ref_id in result.tags else None)
            (T, err), trusted = self._choose(tag_id, cands, stamp, fallback)
            if err > self.MAX_REPROJ_ERR_PX:
                continue
            result.tags[tag_id] = (T, detections[tag_id], err)
            if trusted:
                self._prev[tag_id] = (stamp, T[:3, :3])

        result.ref_visible = self.ref_id in result.tags
        result.obj_visible = self.obj_id in result.tags
        if result.ref_visible:
            self._last_T_cam_ref = result.tags[self.ref_id][0]
            self._last_ref_stamp = stamp
        can_hold = (self.hold_ref and self._last_ref_stamp is not None
                    and stamp - self._last_ref_stamp <= self.REF_HOLD_TIMEOUT_S)
        T_cam_ref = self._last_T_cam_ref if result.ref_visible or can_hold else None

        if T_cam_ref is not None and result.obj_visible:
            T_cam_obj = result.tags[self.obj_id][0]
            result.T_world_obj = np.linalg.inv(T_cam_ref) @ T_cam_obj @ self.T_tag_point
        return result

    def draw(self, frame, result):
        for tag_id, (T, corners, _) in result.tags.items():
            pts = corners.astype(int).reshape(-1, 1, 2)
            cv2.polylines(frame, [pts], True, (0, 255, 0), 2)
            rvec = cv2.Rodrigues(T[:3, :3])[0]
            cv2.drawFrameAxes(frame, self.K, self.dist, rvec, T[:3, 3], self.tag_sizes[tag_id] * 0.5)
            x0, y0 = corners[0].astype(int)
            cv2.putText(frame, f"id{tag_id} {np.linalg.norm(T[:3, 3]):.2f}m", (x0, y0 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        h, w = frame.shape[:2]
        cv2.rectangle(frame, (0, 0), (w, 60), (0, 0, 0), -1)
        if result.valid:
            x, y, z = result.position
            r, p, yw = result.rpy_deg
            line1 = f"obj in world [m]: x={x:+.3f} y={y:+.3f} z={z:+.3f}"
            line2 = f"rpy [deg]: {r:+6.1f} {p:+6.1f} {yw:+6.1f}"
            color = (0, 255, 0)
        else:
            missing = [str(i) for i, v in ((self.ref_id, result.ref_visible),
                                           (self.obj_id, result.obj_visible)) if not v]
            line1, line2, color = f"tag {', '.join(missing)} not visible", "", (0, 0, 255)
        cv2.putText(frame, line1, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        cv2.putText(frame, line2, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        return frame


def parse_tag_sizes(text):
    sizes = {}
    for item in text.split(","):
        k, v = item.split(":")
        sizes[int(k)] = float(v)
    return sizes
