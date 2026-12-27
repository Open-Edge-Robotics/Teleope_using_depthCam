"""RealSense(D435i) 깊이 카메라 텔레옵: 손바닥의 실제 3D 위치(m)로 SO-101 조종.

방향 기준 두 가지:
  기본    : 로봇 앞 = 사람 오른쪽(로봇 쪽으로 뻗는 방향, 'f'로 등록). 책상 위 고정 로봇을 옆에서 볼 때.
  --ego  : 로봇 앞 = 카메라 쪽(내 앞), 로봇 왼쪽 = 내 왼쪽. 로봇이 돌아다닐 때(사족보행 위 등) 로봇 몸 기준 조종.
           로봇이 어느 쪽을 보든 팔은 늘 같은 방향(화면 쪽)으로 뻗음 -> 카메라는 모니터 위에서 나를 보게,
           어깨에서 약 1.2m (팔을 다 뻗어도 손이 카메라에서 50cm 이상). 'f' 보정 필요 없음.
'위'는 D435i 가속도계로 잰 실제 위 (카메라를 숙여 놓아도 손 높이와 앞뒤가 안 섞임).

사람 손 -> 로봇 (세 장 캡처로 확인한 대응):
  - 로봇 쪽으로 팔을 뻗기 (--ego: 화면 쪽으로 내밀기) -> 로봇 손목점이 앞으로 (받침대에서의 거리)
  - 로봇 기준 좌우 (기본: 카메라 쪽 앞뒤, --ego: 내 좌우) -> 1번 회전
  - 손 높이               -> 로봇 손목점 높이
  - 손등 방향(위아래)       -> 그리퍼 위아래 (4번), p로 고정. 손목 -> 손가락 뿌리 (손을 쥐고 펴도 안 변함)
  - 팔뚝을 돌린 각         -> 손목 돌림 (5번), r로 고정. 손바닥이 아래 = 0, 악수 자세 = -90 (--roll palm: 이전 방식)
  - 다섯 손가락 펴짐/쥠     -> 그리퍼 (6번)
손 위치/방향은 MediaPipe가 찾은 손바닥 점(손목, 손가락 뿌리 4개)의 깊이를 읽어 실제 3D로 계산 (깊이 추정 안 함).
깊이 오검출 방지: 멈춘 깊이 프레임은 안 씀(rs_cam), 손바닥 점끼리 깊이가 10cm 넘게 다르면 그 점 제외,
손이 어깨보다 25cm 넘게 뒤면 배경을 읽은 것으로 보고 무시.
연결(SPACE) 직후 손 위치 5번의 중앙값을 기준으로 잡고, 이후로는 손을 잠깐 놓쳐도 같은 기준(절대 위치)으로 따라감.

실행:
  python rs_teleop.py               # 미리보기 (가상 로봇)
  python rs_teleop.py --robot       # 실제 로봇
  python rs_teleop.py --robot --record
  python rs_teleop.py --robot --ego # 로봇 몸 기준 (사족보행 등)
키:
  f     : '로봇 앞' 방향 등록 - 오른팔을 로봇 쪽으로 쭉 뻗은 채로 누름 (rs_axes.json 저장, 한 번만. --ego에선 안 씀)
  SPACE : 연결/해제. 연결하면 로봇이 먼저 시작 자세로 간 뒤, 그때 손 위치가 기준 (손을 접은 자세로 잠깐 멈춤)
  (기본) 손 위치는 내 오른쪽 어깨 기준 -> 몸을 숙이거나 의자를 움직여도 로봇이 안 밀림 (--camera-ref: 카메라 기준)
  c / h : 중간 재조정. c = 로봇은 그 자리에서 지금 손을 다시 맞춤, h = 시작 자세로 보낸 뒤 다시 맞춤
  p / r : 그리퍼 위아래 / 손목 돌림 고정·해제
  1/2/3 : 자세 캡처 (captures/rs_N.*)
  q/ESC : 종료
"""
import argparse
import json
import time

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

import arm_teleop as at
import ee_teleop as ee
from rs_cam import RSCamera
from so101_kin import SO101Kinematics

AXES_PATH = at.HERE / "rs_axes.json"
# 사람 손 이동(m) -> 로봇 손목점 이동 배율. 캡처: 팔 접음 -> 쭉 뻗음 약 45cm 이동에 로봇 손목점 8.5 -> 28.6cm(20cm)
S_FWD, S_UP = 0.55, 0.45   # 앞: 사람 최대 뻗음 약 40cm가 0.45배로는 로봇 최대 거리(24.5cm)에 못 미쳐 0.55로
PAN_DEG_PER_M = 150.0        # 로봇 기준 왼쪽으로 손 1cm -> 1번 약 1.5도
# 시작 자세(팔 접음, 캡처 1)에 대응하는 로봇 자세: 손목점 앞 12cm, 높이 17cm
HOME_Q = {"shoulder_pan": 0.0, "shoulder_lift": -60.0, "elbow_flex": 74.0, "wrist_flex": 0.0, "wrist_roll": 0.0}
SHOULDER_RZ = (0.069, 0.117)  # 로봇 어깨관절: 받침대 축에서 6.9cm, 높이 11.7cm (FK)
REACH_MAX = 0.245            # 어깨관절 -> 손목점 최대 거리 (관절 한계 안 최대 25.1cm, 캡처 3은 21.8cm)
Z_MIN, RAD_MIN = 0.05, 0.06
PALM = [0, 5, 9, 13, 17]     # 손목 + 손가락 뿌리 4개
POS_JUMP = 0.08              # 손 3D 위치가 한 프레임에 8cm 넘게 뛰면 깊이 오검출로 보고 무시 (3프레임까지)
PALM_Z_SPREAD = 0.10         # 손바닥 점 깊이가 중앙값에서 이보다 멀면 그 점은 배경/가림으로 보고 제외
BEHIND_BODY = 0.25           # 손이 오른쪽 어깨보다 이만큼 넘게 멀면 배경 깊이 (실측: 손 63cm, 뒤 벽 140cm)
REF_SAMPLES = 5              # 연결 직후 이 수만큼 손 위치를 모아 중앙값을 기준으로
PITCH_GAIN = 1.0             # 손 위아래 각 -> 그리퍼 위아래 각 배율 (1.0 = 그대로)
PITCH_RATE = 120.0           # 그리퍼 위아래 목표의 최대 변화 속도(도/초)
# 5번 = ROLL_DIR x 팔뚝 회전각 + ROLL_ZERO. 손바닥이 아래 = 0(집게 위아래로 닫힘), 오른손을 악수 자세로(+90) = -90
ROLL_DIR, ROLL_ZERO = -1.0, 0.0
# 로봇 팔꿈치 높이 = 연결 순간 높이 + S_EL x (사람 팔꿈치가 어깨 기준으로 오르내린 양). 손목은 손을 따라가되
# 팔꿈치 높이도 맞추게 절충 (가중치 --elbow-weight, 0이면 손 위치만 = 이전 방식).
# 녹화를 재생해 보니 팔꿈치를 8cm 넘게 올린 11번 중 이전 방식은 로봇 팔꿈치가 9%만 올라감(평균 -1.4cm),
# 가중치 1.0이면 100% 올라감(+1.4cm), 대신 로봇 손목 위치 오차 중앙값 1.1cm (최대 3.2cm)
S_EL = 0.45
Z_EL_RANGE = (0.12, 0.233)   # 로봇 팔꿈치 관절 높이 범위(m). 위팔이 수직일 때 최대 23.3cm
# 그리퍼(6번): 엄지 끝-검지 끝 거리 / 손바닥 길이(pinch). 닫힘 < 0.55, 열림 > 0.75, 사이는 직전 상태 유지.
# 주먹 대신 엄지-검지를 부리처럼 붙여 닫는 사람은
# 다섯 손가락 펴짐으로 재면 20~50% 열림으로 읽혀, 집는 동안 그리퍼가 제대로 닫힌 시간이 4~9%뿐이었음.
# pinch는 닫힘 0.0~0.5 / 열림 0.7~1.4로 깔끔히 갈림 (사이 구간 0.7~3%) -> 같은 녹화에서 닫힘 99~100%
# 벌린 만큼 비례: pinch 0.5 이하 = 0(닫힘, 실측 닫힌 손 0.0~0.5), 1.0 = 100, 그 사이 직선
GRIP_PINCH_ZERO, GRIP_PINCH_FULL = 0.55, 1.0
GRIP_DEADBAND = 5.0                             # 5% 미만은 0 (닫힌 손 떨림으로 살짝 열리지 않게)
GRIP_SMOOTH, GRIP_HOLD = 0.3, 4.0              # 열린 상태 떨림 줄이기: 평활(0~1, 작을수록 부드러움) + 4% 이내 변화는 무시
                                                # (실측: 손을 가만히 벌리고 있어도 pinch가 프레임마다 p95 0.07 = 그리퍼 14% 흔들림)
GRIP_RATE_OPEN, GRIP_RATE_CLOSE = 150.0, 400.0  # %/초: 완전히 여는 데 약 0.6초, 닫기는 즉시
RAW_COLS = ["px", "py", "pz", "palm_pts", "sh_z", "shx", "shy", "shzf", "depth_ok", "pitch_raw", "roll_raw", "pron", "el_h", "grip_raw",
            "pinch", "pinch_vis"]


def open_gripper(open_pct, state, dt):
    """손을 편 정도(0~100) 그대로 그리퍼 0~100. 다섯 손가락 펴짐: 주먹 0 / 쫙 편 손 100 (gripper_calib.json 기준).
    이 값은 카메라 거리와 상관없이 고르고(30~75cm 모두 프레임 떨림 p95 약 4.5) 엄지가 가려져도 덜 흔들림.
    작은 떨림은 평활 + 4% 이내 무시, 5% 미만은 완전히 닫힘, 닫기는 빠르게."""
    if state.get("out") is None:
        state.update(out=0.0, target=0.0, smooth=0.0, open=False)
    g = float(np.clip(open_pct, 0, 100))
    if g < GRIP_DEADBAND:
        state["smooth"], state["target"] = 0.0, 0.0
    else:
        sm = g if state["smooth"] == 0.0 else state["smooth"] + GRIP_SMOOTH * (g - state["smooth"])
        state["smooth"] = sm
        if abs(sm - state["target"]) > GRIP_HOLD:
            state["target"] = sm
    state["open"] = state["target"] > 0
    rate = GRIP_RATE_OPEN if state["target"] > state["out"] else GRIP_RATE_CLOSE
    state["out"] += float(np.clip(state["target"] - state["out"], -rate * dt, rate * dt))
    return state["out"]


def pinch_fused(cam, depth, pts, hand_img, w, h, mp_pinch, buf):
    """엄지-검지 벌림(손바닥 길이 대비) 합성값. 카메라 가까이(60cm 안)에서 MediaPipe 값만 쓰면 52%가 애매한 구간이었음.
    실제 깊이로 잰 손끝 거리(없으면 화면 2D 거리)는 4~7%로 깔끔 -> 5프레임 중앙값.
    다만 엄지가 검지 뒤로 숨으면 깊이/2D는 '닫힘'으로 잘못 읽고 MediaPipe가 맞음 -> 둘 중 큰 값 (닫힘은 둘 다 작을 때만)."""
    px = lambda i: np.array([hand_img[i].x * w, hand_img[i].y * h])
    v = None
    if depth is not None and 0 in pts and 9 in pts:
        t4, t8 = cam.point(depth, *px(4), win=2), cam.point(depth, *px(8), win=2)
        palm = float(np.linalg.norm(pts[9] - pts[0]))
        if t4 is not None and t8 is not None and 0.04 < palm < 0.14                 and abs(t4[2] - pts[9][2]) < 0.08 and abs(t8[2] - pts[9][2]) < 0.08:
            v = float(np.linalg.norm(t4 - t8) / palm)
    if v is None:
        v = float(np.linalg.norm(px(4) - px(8)) / (np.linalg.norm(px(9) - px(0)) + 1e-6))
    buf.append(v)
    del buf[:-5]
    dd = float(np.median(buf))
    # 깊이/2D가 확실히 붙었다고 하면 그대로 (예: 손끝 0.09로 붙은 손을 MediaPipe가 0.68로 읽어 30% 열림)
    # MediaPipe는 깊이/2D가 '닫힘'인데 MediaPipe가 확실히 '열림'(엄지가 검지 뒤로 숨은 경우)일 때만 씀
    if dd < 0.3:
        return dd
    return mp_pinch if (dd < GRIP_PINCH_ZERO and mp_pinch > 0.75) else dd


def pinch_gripper(pinch, visible, state, dt):
    """엄지-검지 벌린 만큼 그리퍼 0~100 (직선 비례). 닫힌 손(0.5 이하)은 0.
    엄지·검지가 화면에서 앞뒤로 겹쳐 보이면(visible 작음) 측정을 안 믿고 직전 목표 유지."""
    if state.get("out") is None:
        state.update(out=0.0, target=0.0)
    if visible >= ee.GRIP_VISIBLE_MIN:
        g = float(np.clip((pinch - GRIP_PINCH_ZERO) / (GRIP_PINCH_FULL - GRIP_PINCH_ZERO), 0, 1)) * 100.0
        if g < GRIP_DEADBAND:
            state["smooth"], state["target"] = 0.0, 0.0          # 닫기는 즉시
        else:
            sm = state.get("smooth") or 0.0
            sm = g if sm == 0.0 else sm + GRIP_SMOOTH * (g - sm)
            state["smooth"] = sm
            if abs(sm - state["target"]) > GRIP_HOLD:          # 작은 흔들림은 무시
                state["target"] = sm
    state["open"] = state["target"] > 0
    target = state["target"]
    rate = GRIP_RATE_OPEN if target > state["out"] else GRIP_RATE_CLOSE
    state["out"] += float(np.clip(target - state["out"], -rate * dt, rate * dt))
    return state["out"]


class KalmanPos:
    """손 3D 위치용 등속 칼만 필터 (One Euro와 같은 호출 방식: f(p, t), reset()).
    녹화 재생 비교: One Euro 대비 지연 약 1프레임(~50ms) 줄고, 멈춘 손 떨림은 약 20% 늘어남
    (중앙값 1.8 -> 2.3mm). 예측과 너무 다른 측정(깊이 오검출)은 받지 않음."""

    def __init__(self, q=0.3, r=1e-4):
        self.q, self.r = q, r
        self.reset()

    def reset(self):
        self.x, self.P, self.t = None, None, None

    def __call__(self, p, t):
        p = np.asarray(p, float)
        if self.x is None:
            self.x, self.P, self.t = np.r_[p, np.zeros(3)], np.eye(6) * 0.01, t
            return p.copy()
        dt = max(t - self.t, 1e-3)
        self.t = t
        F = np.eye(6)
        F[:3, 3:] = np.eye(3) * dt
        G = np.r_[np.eye(3) * dt ** 2 / 2, np.eye(3) * dt]
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + G @ G.T * self.q
        H = np.c_[np.eye(3), np.zeros((3, 3))]
        S = H @ self.P @ H.T + np.eye(3) * self.r
        y = p - H @ self.x
        if y @ np.linalg.solve(S, y) < 25:
            K = self.P @ H.T @ np.linalg.inv(S)
            self.x = self.x + K @ y
            self.P = (np.eye(6) - K @ H) @ self.P
        return self.x[:3].copy()


class DepthWriter:
    """녹화용 원본 깊이 저장: 컬러에 정렬된 깊이를 16비트 PNG(mm)로, 별도 스레드에서 (본 루프 속도 유지).
    depth.avi는 색으로 바꾼 영상이라 거리값을 정확히 되살릴 수 없어서 재생 분석용으로 따로 남김.
    대기열이 차면(디스크가 느리면) 그 프레임은 건너뛰고 개수만 셈."""

    def __init__(self, folder):
        import queue
        import threading
        self.folder = folder
        folder.mkdir(parents=True, exist_ok=True)
        self.q, self.dropped, self.saved = queue.Queue(maxsize=64), 0, 0
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()

    def put(self, idx, depth_m):
        mm = np.clip(depth_m * 1000.0, 0, 65535).astype(np.uint16)
        try:
            self.q.put_nowait((idx, mm))
        except Exception:
            self.dropped += 1

    def _run(self):
        while True:
            item = self.q.get()
            if item is None:
                return
            idx, mm = item
            cv2.imwrite(str(self.folder / f"{idx:06d}.png"), mm, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            self.saved += 1

    def close(self):
        self.q.put(None)
        self.th.join(timeout=30)
        print(f"[record] 원본 깊이 {self.saved}장 저장" + (f", {self.dropped}장 건너뜀(디스크 느림)" if self.dropped else ""))


def _signed_angle(ref, vec, axis):
    return float(np.degrees(np.arctan2(np.dot(np.cross(ref, vec), axis), np.dot(ref, vec))))


class Pronation:
    """팔뚝(팔꿈치 -> 손목) 축 둘레로 손바닥이 돈 각(도): 0 = 손바닥이 아래, 오른손을 악수 자세로 돌리면 +90.
    로봇 자세와 무관한 사람 관절각이라 '집게 방향에 맞추고 180도 떨어진 두 해 중 고르던' 이전 방식의 뒤집힘이 없음
    (녹화 재생: 40도 넘는 튐 9.1% -> 0.5%, 같은 손 자세에서 이전 방식은 -24~+131로 흩어짐).
    기준은 아래(중력) 방향. 팔뚝이 수직에 가까우면(손을 들어 올림) 팔꿈치 굽힘 평면 기준으로 넘겨받음
    (두 기준이 다 보일 때 차이를 계속 학습해 두어 넘어갈 때 값이 안 튐)."""

    def __init__(self):
        self.offset, self.last, self.bad = None, None, 0

    def __call__(self, E, W, S, n, up):
        """한 프레임에 100도 넘게 바뀌면 뒤집힘 오검출로 보고 None (8프레임 넘게 이어지면 인정).
        예: 팔을 몸 옆으로 내린 순간 13 -> 175 -> 18도로 뒤집혀 5번이 -169까지 2.5초 돌아갔음."""
        phi = self._raw(E, W, S, n, up)
        if phi is None:
            return None
        if self.last is not None and abs(at.wrap180(phi - self.last)) > 100 and self.bad < 8:
            self.bad += 1
            return None
        if self.last is not None:      # ±180 경계에서 끊기지 않게 연속 각으로 (175 -> -177 이 아니라 183)
            phi = self.last + at.wrap180(phi - self.last)
            if abs(phi) > 270:          # 한 방향으로 계속 돌아 쌓인 경우 되돌림
                phi = at.wrap180(phi)
        self.last, self.bad = phi, 0
        return phi

    def _raw(self, E, W, S, n, up):
        """E/W/S = 팔꿈치/손목/어깨 3D (S 없으면 None), n = 손바닥 법선, up = 실제 위 (모두 카메라 좌표)."""
        a = at.unit(W - E)
        nperp = n - np.dot(n, a) * a
        if np.linalg.norm(nperp) < 0.3 * np.linalg.norm(n):      # 손바닥이 팔뚝 방향을 봄 (거의 없음)
            return None
        nperp = at.unit(nperp)
        g = -up - np.dot(-up, a) * a
        e = np.cross(at.unit(E - S), a) if S is not None else np.zeros(3)
        phi_g = _signed_angle(at.unit(g), nperp, a) if np.linalg.norm(g) > 0.42 else None   # 팔뚝이 수직에서 25도 이상
        phi_e = _signed_angle(at.unit(e), nperp, a) if np.linalg.norm(e) > 0.35 else None   # 팔꿈치가 20도 이상 굽음
        if phi_g is not None and phi_e is not None:
            d = at.wrap180(phi_g - phi_e)
            self.offset = d if self.offset is None else self.offset + 0.1 * at.wrap180(d - self.offset)
        if phi_g is not None:
            return phi_g
        if phi_e is not None and self.offset is not None:
            return at.wrap180(phi_e + self.offset)
        return None


def load_axes(ego=False, up_imu=None):
    """카메라 좌표 -> 로봇 기준 (앞, 위) 방향.
    위: 가속도계 값(up_imu)이 있으면 그것, 없으면 카메라 위(-y).
    앞: ego면 카메라 쪽(-z, 사람이 카메라를 보고 있을 때 사람 앞), 아니면 rs_axes.json('f'로 등록) 또는
    사람 오른쪽(카메라 -x)."""
    up = np.array(up_imu, float) if up_imu is not None else np.array([0.0, -1.0, 0.0])
    if ego:
        return np.array([0.0, 0.0, -1.0]), up
    fwd = np.array([-1.0, 0.0, 0.0])
    if AXES_PATH.exists():
        d = json.loads(AXES_PATH.read_text())
        fwd = np.array(d["fwd"])
        if up_imu is None:
            up = np.array(d["up"])
    return fwd, up


def axes_matrix(fwd, up):
    up = at.unit(up)
    fwd = at.unit(fwd - np.dot(fwd, up) * up)
    left = np.cross(up, fwd)
    return np.stack([fwd, left, up])     # 행: 로봇 x(앞), y(왼쪽), z(위)


def measure_hand(cam, depth, pose_img, hand_img, w, h):
    """손바닥 점(손목 + 손가락 뿌리 4개)의 실제 3D (카메라 좌표, m).
    반환 (pts {랜드마크: xyz} 또는 None, info {"why": 실패 사유, "sh_z": 어깨 깊이, "sh": 어깨 3D})."""
    info = {"why": None, "sh_z": None, "sh": None}
    pts = {}
    for i in PALM:
        p = cam.point(depth, hand_img[i].x * w, hand_img[i].y * h)
        if p is not None:
            pts[i] = p
    if len(pts) < 3:
        info["why"] = f"palm depth {len(pts)}/5"
        return None, info
    zmed = float(np.median([p[2] for p in pts.values()]))
    pts = {i: p for i, p in pts.items() if abs(p[2] - zmed) < PALM_Z_SPREAD}
    if len(pts) < 3:
        info["why"] = "palm depth inconsistent"
        return None, info
    sh = cam.point(depth, pose_img[at.R_SHOULDER].x * w, pose_img[at.R_SHOULDER].y * h, win=6)
    if sh is not None:
        info["sh_z"], info["sh"] = float(sh[2]), sh
        if zmed > sh[2] + BEHIND_BODY:
            info["why"] = f"hand {zmed * 100:.0f}cm behind shoulder {sh[2] * 100:.0f}cm (background)"
            return None, info
    return pts, info


def palm_normal_mp(hand_img, w, h):
    """MediaPipe 손 랜드마크(화면좌표 + 상대 깊이)로 손바닥 법선 (오른손: 손바닥 쪽). 손 모양 모델이 가려진 점도
    추정해 주므로, 손이 옆으로 서서 새끼 쪽이 가려질 때 실제 깊이(앞면을 읽음)보다 안정적 (재생 비교로 확인)."""
    P = ee.hand_img3d(hand_img, w, h)
    return np.cross(P[5] - P[0], P[17] - P[0])


def hand_dirs(pts, hand_img, w, h):
    """(손등 방향, 손바닥 법선) 카메라 좌표.
    손등 방향 = 손목 -> 손가락 뿌리 4개 중심. MediaPipe 화면좌표 3D로 계산 (위아래 각만 쓰므로 z 부호 뒤집힘과 무관).
    손바닥 법선 = 깊이로 읽은 손바닥 점들(4~5개)에 맞춘 평면, 3점뿐이면 손목/검지뿌리/새끼뿌리 외적,
    그것도 없으면 MediaPipe 화면좌표 3D."""
    P = ee.hand_img3d(hand_img, w, h)
    # 손등 축(손목 -> 손가락 뿌리 4개 중심): 손가락을 쥐고 펴도 안 변함. 그리퍼를 다섯 손가락 펴짐으로 바꾼 뒤
    # 중지 방향을 쓰면 손을 쥐고 펼 때 80도 바뀌어 4번이 34도씩 따라 움직였음
    d = P[[5, 9, 13, 17]].mean(axis=0) - P[0]
    if not all(i in pts for i in (0, 5, 17)):
        return d, np.cross(P[5] - P[0], P[17] - P[0])
    n = np.cross(pts[5] - pts[0], pts[17] - pts[0])
    Q = np.array([pts[i] for i in PALM if i in pts])
    if len(Q) >= 4:     # 점이 많을수록 깊이 잡음(2m에서 약 2.5cm)에 덜 흔들림. 부호는 외적 방향에 맞춤
        nf = np.linalg.svd(Q - Q.mean(axis=0))[2][2]
        n = nf * np.linalg.norm(n) * (1.0 if np.dot(nf, n) >= 0 else -1.0)
    return d, n


def clamp_cyl(rad, z):
    """손목점 (받침대에서 거리, 높이)를 팔이 닿는 범위로: 어깨관절에서 REACH_MAX 이내, 바닥/받침대 근처 금지."""
    rad, z = max(rad, RAD_MIN), max(z, Z_MIN)
    v = np.array([rad - SHOULDER_RZ[0], z - SHOULDER_RZ[1]])
    n = np.linalg.norm(v)
    if n > REACH_MAX:
        v = v / n * REACH_MAX
        rad, z = SHOULDER_RZ[0] + v[0], SHOULDER_RZ[1] + v[1]
    return rad, z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", action="store_true")
    ap.add_argument("--port", default="COM3")
    ap.add_argument("--id", default=at.default_robot_id(), help="로봇 캘리브레이션 이름 (생략 시 자동)")
    ap.add_argument("--max-step", type=float, default=3.0)
    ap.add_argument("--record", action="store_true")
    ap.add_argument("--no-log", action="store_true")
    ap.add_argument("--engage", action="store_true", help="시작하자마자 연결 (테스트용)")
    ap.add_argument("--ego", action="store_true",
                    help="로봇 앞 = 카메라 쪽(내 앞), 로봇 왼쪽 = 내 왼쪽 (로봇이 돌아다닐 때, 'f' 불필요)")
    ap.add_argument("--roll", choices=["forearm", "palm"], default="forearm",
                    help="5번 계산: forearm = 팔뚝 축 둘레 회전각(기본), palm = 이전 방식(손바닥 법선을 집게 방향에 맞춤)")
    ap.add_argument("--no-raw-depth", action="store_true", help="--record 때 원본 깊이(16비트 PNG) 저장 안 함")
    ap.add_argument("--filter", choices=["oneeuro", "kalman"], default="oneeuro",
                    help="손 위치 필터: oneeuro = 떨림 적음(기본), kalman = 반응 약 50ms 빠름, 떨림 조금 더")
    ap.add_argument("--camera-ref", action="store_true", help="손 위치를 카메라 기준으로 (이전 방식, 기본은 내 어깨 기준)")
    ap.add_argument("--no-imu", action="store_true", help="가속도계로 카메라 기울기 보정 안 함 (카메라 위 = -y)")
    ap.add_argument("--grip", choices=["pinch", "fingers"], default="fingers",
                    help="그리퍼: fingers = 손을 편 정도만큼 (주먹 0 ~ 쫙 편 손 100, 기본), pinch = 엄지-검지 거리")
    ap.add_argument("--elbow-weight", type=float, default=1.0,
                    help="로봇 팔꿈치 높이가 사람 팔꿈치 높이를 따르는 정도 (0 = 손 위치만, 1 = 기본)")
    args = ap.parse_args()

    kin = SO101Kinematics()
    lim = at.load_robot_limits(args.id)
    limits = {j: (-lim[j], lim[j]) for j in at.ARM_JOINTS}

    pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(at.HERE / "models/pose_landmarker_full.task")),
        running_mode=vision.RunningMode.VIDEO, num_poses=1))
    hands = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(at.HERE / "models/hand_landmarker.task")),
        running_mode=vision.RunningMode.VIDEO, num_hands=2))
    cam = RSCamera(imu=not args.no_imu)
    fwd_ax, up_ax = load_axes(args.ego, cam.up)
    up_ax = at.unit(up_ax)
    M = axes_matrix(fwd_ax, up_ax)
    robot = None
    if args.robot:
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
        robot = SO101Follower(SO101FollowerConfig(port=args.port, id=args.id))
        try:
            at.connect_robot(robot)
        except Exception:
            cam.stop()
            raise

    sim_q = dict(ee.SIM_START)

    def read_robot():
        if robot:
            obs = robot.get_observation()
            return {j: float(obs[f"{j}.pos"]) for j in at.JOINTS}
        return dict(sim_q)

    goal = read_robot()
    actual = dict(goal)
    engaged = go_home = args.engage
    ref, ref_buf = None, []
    f_pos = KalmanPos() if args.filter == "kalman" else ee.OneEuro(ee.TARGET_MIN_CUTOFF, ee.TARGET_BETA)
    f_el = ee.OneEuro(ee.TARGET_MIN_CUTOFF, ee.TARGET_BETA)
    # 어깨 기준: 손 위치 - 오른쪽 어깨 위치. 몸(어깨)은 천천히 움직이므로 강하게 평활 (0.5Hz)
    # 조작 중 어깨가 카메라 기준 143~151cm로 오가서 손을 안 움직여도 로봇이 밀렸음
    f_sh = ee.OneEuro(0.5, 0.0)
    sh_state = {"v": None}
    f_pitch = ee.OneEuro(1.0, 0.005)
    f_roll = ee.OneEuro(ee.MIN_CUTOFF * 1.5, ee.BETA)
    pos_state, pitch_cmd = {"v": None, "bad": 0}, {"v": None, "t": 0.0}
    roll_state, grip_state, roll_prev = {"v": None, "bad": 0, "out": None}, {}, None
    pinch_buf = []
    pronation = Pronation()
    pitch_lock = roll_lock = None
    last_seen, t0 = 0.0, time.monotonic()
    history, cmd, hand_log, ik_err = [], {}, {}, 0.0
    rec_dir, rec_video, rec_depth, raw_depth, rec_idx = None, None, None, None, 0
    if args.record:
        rec_dir = at.HERE / "recordings" / time.strftime("rs_%Y%m%d_%H%M%S")
        rec_dir.mkdir(parents=True)
        log = at.CsvLog(rec_dir / "data.csv", RAW_COLS)
        if not args.no_raw_depth:
            raw_depth = DepthWriter(rec_dir / "depth_raw")
        (rec_dir / "meta.json").write_text(json.dumps({
            "color_intrinsics": {"width": cam.intr.width, "height": cam.intr.height, "fx": cam.intr.fx, "fy": cam.intr.fy,
                                 "ppx": cam.intr.ppx, "ppy": cam.intr.ppy},
            "mode": cam.mode, "up_cam": up_ax.tolist(), "fwd_cam": at.unit(fwd_ax).tolist(), "ego": args.ego,
            "roll_mode": args.roll, "camera_tilt_deg": cam.tilt,
            "notes": "video.avi/depth.avi are mirrored; depth_raw/NNNNNN.png = aligned depth (uint16 mm, NOT mirrored), "
                     "NNNNNN = data.csv row index (missing file = stale depth)"}, indent=1))
    else:
        log = None if args.no_log else at.CsvLog(at.HERE / "logs" / time.strftime("rs_%Y%m%d_%H%M%S.csv"), RAW_COLS)
    fps_t, fps_n, fps = time.monotonic(), 0, 0.0
    print(__doc__)
    if args.ego:
        axes_label = "EGO (robot fwd = toward camera, left = my left)"
        print("[axes] ego: 로봇 앞 = 카메라 쪽(내 앞), 로봇 왼쪽 = 내 왼쪽 ('f' 불필요, 카메라를 정면으로 보고 조종)")
    elif AXES_PATH.exists():
        axes_label = "calibrated (f)"
        print("[axes] rs_axes.json 사용 (카메라 각도를 바꿨으면 'f'로 다시 등록)")
    else:
        axes_label = "DEFAULT (press f with arm extended to robot)"
        print("[axes] 기본값 (로봇 앞 = 사람 오른쪽). 'f'로 등록 권장")
    up_label = f"up: accelerometer (camera tilt {cam.tilt:.0f} deg)" if cam.up is not None else "up: camera -y (no accel)"
    try:
        while True:
            ok, color, depth = cam.read()
            if not ok:
                continue
            now = time.monotonic()
            h, w = color.shape[:2]
            img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(color, cv2.COLOR_BGR2RGB))
            ts = int((now - t0) * 1000)
            pres, hres = pose.detect_for_video(img, ts), hands.detect_for_video(img, ts)

            meas, pose_img, hand_img, status = None, None, None, "no hand"
            raw_log = {"depth_ok": float(depth is not None)}
            if depth is None:
                status = "DEPTH STALE (frame skipped)"
            if pres.pose_landmarks and hres.hand_landmarks:
                pose_img = pres.pose_landmarks[0]
                hi = at.pick_right_hand(hres, pose_img[at.R_WRIST])
                if hi is not None:
                    hand_img = hres.hand_landmarks[hi]
                    hw = np.array([[p.x, p.y, p.z] for p in hres.hand_world_landmarks[hi]])
                    pts, info = measure_hand(cam, depth, pose_img, hand_img, w, h) if depth is not None else (None, {})
                    if info.get("sh_z") is not None:
                        raw_log["sh_z"] = info["sh_z"]
                    # 어깨 갱신 (몸은 천천히 움직이므로 강하게 평활). 한 번에 10cm 넘게 튀면 오검출로 보되 10프레임 이어지면 인정
                    sh = info.get("sh")
                    if sh is not None:
                        if sh_state["v"] is None or np.linalg.norm(sh - sh_state["v"]) < 0.10 or sh_state.get("bad", 0) >= 10:
                            if sh_state.get("bad", 0) >= 10:
                                f_sh.reset()
                            sh_state["v"], sh_state["bad"] = f_sh(sh, now), 0
                        else:
                            sh_state["bad"] = sh_state.get("bad", 0) + 1
                    if pts is not None and sh_state["v"] is None and not args.camera_ref:
                        pts, info["why"] = None, "shoulder depth not seen yet (show right shoulder)"
                    if pts is None:
                        status = f"hand, {info['why']}" if info.get("why") else status
                    else:
                        p3 = np.median(np.array(list(pts.values())), axis=0)
                        # 남은 오검출(한두 프레임 튐) 무시. 3프레임 넘게 이어지면 실제 움직임으로 인정
                        if pos_state["v"] is not None and np.linalg.norm(p3 - pos_state["v"]) > POS_JUMP \
                                and pos_state["bad"] < 3:
                            p3, pos_state["bad"] = pos_state["v"], pos_state["bad"] + 1
                        else:
                            pos_state.update(v=p3, bad=0)
                        # 어깨 기준 손 위치 (이번 프레임에 어깨를 못 읽으면 직전 어깨 값)
                        if not args.camera_ref:
                            raw_log.update(shx=sh_state["v"][0], shy=sh_state["v"][1], shzf=sh_state["v"][2])
                            p3 = p3 - sh_state["v"]
                        p3f = f_pos(p3, now)
                        d_cam, n_cam = hand_dirs(pts, hand_img, w, h)
                        n_r, d_r = at.unit(M @ n_cam), at.unit(M @ d_cam)
                        pitch = ee.pitch_of(d_r)
                        # 5번용 팔뚝 회전각: 팔꿈치(자세 랜드마크) / 손목(손바닥 깊이) 3D + MediaPipe 손바닥 법선
                        el = cam.point(depth, pose_img[at.R_ELBOW].x * w, pose_img[at.R_ELBOW].y * h, win=5)
                        wr = pts.get(0)
                        pron = None
                        if el is not None and wr is not None and np.linalg.norm(wr - el) > 0.12:
                            pron = pronation(el, wr, info.get("sh"), palm_normal_mp(hand_img, w, h), up_ax)
                        # 사람 팔꿈치 높이 (오른쪽 어깨 기준, m) -> 로봇 팔꿈치 높이 목표
                        el_h = None
                        if el is not None and info.get("sh") is not None:
                            el_h = float(f_el(np.array([np.dot(el - info["sh"], up_ax)]), now)[0])
                        meas = {"p3": p3f, "n": n_r, "pitch": float(f_pitch(np.array([pitch]), now)[0]),
                                "grip": ee.grip_from_fingers(hw), "pron": pron, "el_h": el_h,
                                "pinch": pinch_fused(cam, depth, pts, hand_img, w, h, at.hand_metrics(hw)["pinch"], pinch_buf),
                                "pinch_vis": ee.pinch_visible(ee.hand_img3d(hand_img, w, h))}
                        raw_log.update(px=p3[0], py=p3[1], pz=p3[2], palm_pts=len(pts), pitch_raw=pitch,
                                       grip_raw=meas["grip"] * 100, pinch=meas["pinch"], pinch_vis=meas["pinch_vis"])
                        if pron is not None:
                            raw_log["pron"] = pron
                        if el_h is not None:
                            raw_log["el_h"] = el_h
                        status = f"tracking, hand {p3f[2] * 100:.0f}cm from cam"
            if meas is not None:
                last_seen = now
            tracking = now - last_seen < ee.LOST_TIMEOUT

            # 연결(SPACE)/h: 먼저 로봇을 시작 자세(HOME_Q)로 실제로 보낸 뒤 기준을 잡음. 예전에는 기준만 HOME으로 잡고
            # 로봇은 지금 자세에서 IK로 이어 가서, 팔꿈치 높이 항 + 연속성 때문에 다른 자세(위팔 뒤로 젖힘)에서 시작하는 일이 있었음
            if engaged and ref is None and go_home is True:
                home = dict(HOME_Q, gripper=0.0)
                for j in at.JOINTS:
                    goal[j] += float(np.clip(home[j] - goal[j], -args.max_step, args.max_step))
                if robot:
                    robot.send_action({f"{j}.pos": v for j, v in goal.items()})
                else:
                    sim_q = dict(goal)
                status = "homing: robot -> start pose"
                if max(abs(home[j] - actual[j]) for j in at.ARM_JOINTS) < 4.0 or not robot:
                    goal.update(home)
                    go_home = "done"
                    ref_buf = []
            elif engaged and meas is not None and ref is None:
                ref_buf.append(meas["p3"].copy())
                status = f"engaging: hold still ({len(ref_buf)}/{REF_SAMPLES})"
                if len(ref_buf) >= REF_SAMPLES:
                    q_now = dict(goal)
                    q_ref = dict(HOME_Q) if go_home == "done" else q_now
                    go_home = False
                    wp = kin.fk(q_ref, ee.IK_POINT)[:3, 3]
                    ref = {"p3": np.median(np.array(ref_buf), axis=0), "rad": float(np.hypot(wp[0], wp[1])),
                           "az": float(np.arctan2(wp[1], wp[0])), "z": float(wp[2]), "roll_sign": kin.roll_sign(q_now),
                           "el_h": meas["el_h"], "ez": float(kin.fk(q_ref, "elbow_flex")[2, 3]),
                           # 4번도 연결 순간 기준: 손등 각은 평소 자세가 +73도(거의 수직)라 그대로 쓰면 그리퍼가 위로 서서
                           # 한계(-79)에 걸려 반대로 움직였음 -> 연결 후 꺾은 만큼만
                           "pitch_h": meas["pitch"], "pitch_r": float(kin.gripper_pitch_roll(q_ref)[0])}
                    ref_buf = []
                    roll_state, roll_prev = {"v": None, "bad": 0, "out": None}, None
                    f_roll.reset()
                    print("[clutch] 기준: 손", np.round(ref["p3"] * 100, 1), "cm -> 로봇 손목점 거리", round(ref["rad"] * 100, 1),
                          "높이", round(ref["z"] * 100, 1))

            if engaged and meas is not None and ref is not None:
                dlt = M @ (meas["p3"] - ref["p3"])          # 로봇 기준 (앞, 왼쪽, 위) 이동(m)
                rad, z = clamp_cyl(ref["rad"] + S_FWD * dlt[0], ref["z"] + S_UP * dlt[2])
                az = ref["az"] + np.radians(PAN_DEG_PER_M * dlt[1])
                target = np.array([rad * np.cos(az), rad * np.sin(az), z])
                hand_log = {"shoulder_pan": dlt[1] * 100, "shoulder_lift": dlt[2] * 100, "elbow_flex": dlt[0] * 100,
                            "wrist_flex": meas["pitch"]}
                # 팔꿈치 높이 목표: 연결 때 팔꿈치를 못 봤으면 처음 보이는 순간을 기준으로 (그때 로봇 높이 그대로)
                ez_t = None
                if meas["el_h"] is not None and args.elbow_weight > 0:
                    if ref["el_h"] is None:
                        ref["el_h"], ref["ez"] = meas["el_h"], float(kin.fk(goal, "elbow_flex")[2, 3])
                    ez_t = float(np.clip(ref["ez"] + S_EL * (meas["el_h"] - ref["el_h"]), *Z_EL_RANGE))
                q_des, ik_err = kin.ik_position(target, dict(goal), limits, ee.IK_POINT,
                                                elbow_z=ez_t, elbow_w=args.elbow_weight,
                                                # 팔꿈치 높이까지 맞추면 해가 둘(위팔 앞/뒤)이라 한 프레임에 2번이 55도씩 뒤집혔음
                                                # -> 직전 자세에 붙어 있게 (재생: 15도 넘는 점프 4~7번 -> 0번)
                                                reg=3e-3 if ez_t is not None else 1e-4)
                # 4번: 손가락 위아래 각 x PITCH_GAIN = 그리퍼 위아래 각 (초당 PITCH_RATE도까지)
                pitch_des = pitch_lock if pitch_lock is not None else float(np.clip(
                    ref["pitch_r"] + PITCH_GAIN * (meas["pitch"] - ref["pitch_h"]), -90, 90))
                if pitch_cmd["v"] is None:
                    pitch_cmd["v"] = kin.gripper_pitch_roll(goal)[0]
                dt = max(now - pitch_cmd["t"], 1e-3) if pitch_cmd["t"] else 1 / 25
                pitch_cmd["v"] += float(np.clip(pitch_des - pitch_cmd["v"], -PITCH_RATE * dt, PITCH_RATE * dt))
                pitch_cmd["t"] = now
                q_des = kin.solve_wrist(q_des, pitch_cmd["v"], None, limits)
                # 5번: forearm = 팔뚝 회전각 그대로 (못 재면 직전 값 유지)
                #      palm = 이전 방식 (집게 닫히는 방향 // 손바닥 법선, 지금 각에 가까운 해)
                prev_roll = roll_state["v"] if roll_state["v"] is not None else float(goal["wrist_roll"])
                raw_roll = prev_roll
                if args.roll == "forearm":
                    if meas["pron"] is not None:
                        raw_roll = float(np.clip(ROLL_DIR * meas["pron"] + ROLL_ZERO, *limits["wrist_roll"]))
                    n_p = np.zeros(3)
                else:
                    d_g, c0 = kin.gripper_close_dir(dict(q_des, wrist_roll=0.0))
                    n_p = meas["n"] - np.dot(meas["n"], d_g) * d_g
                if args.roll == "palm" and np.linalg.norm(n_p) >= ee.ROLL_ALIGN_MIN:
                    n_p = n_p / np.linalg.norm(n_p)
                    ang = np.degrees(np.arctan2(np.dot(np.cross(c0, n_p), d_g), np.dot(c0, n_p)))
                    base = ang / ref["roll_sign"] + ee.ROLL_TRIM
                    cands = [at.wrap180(base + k) for k in (0.0, 180.0)]
                    cands = [c for c in cands if limits["wrist_roll"][0] <= c <= limits["wrist_roll"][1]] or cands
                    raw_roll = min(cands, key=lambda c: abs(c - prev_roll))
                raw_log["roll_raw"] = raw_roll
                if roll_state["v"] is None:
                    roll_state.update(v=raw_roll, bad=0)
                if abs(raw_roll - roll_state["v"]) > ee.TWIST_JUMP and roll_state["bad"] < 5:
                    roll_state["bad"] += 1
                else:
                    roll_state["v"], roll_state["bad"] = raw_roll, 0
                rf = float(f_roll(np.array([roll_state["v"]]), now)[0])
                if roll_state["out"] is None:
                    roll_state["out"] = rf
                gap = rf - roll_state["out"]
                if abs(gap) > ee.ROLL_BACKLASH:
                    roll_state["out"] += gap - np.sign(gap) * ee.ROLL_BACKLASH
                q_des["wrist_roll"] = float(np.clip(roll_lock if roll_lock is not None else roll_state["out"], *limits["wrist_roll"]))
                # 6번: pinch = 엄지-검지 붙이면 닫힘 / 떼면 벌린 만큼 열림, fingers = 다섯 손가락 펴짐(이전 방식)
                if args.grip == "pinch":
                    hand_log.update(wrist_roll=raw_roll, gripper=meas["pinch"] * 100)
                    g = pinch_gripper(meas["pinch"], meas["pinch_vis"], grip_state, dt)
                else:
                    hand_log.update(wrist_roll=raw_roll, gripper=meas["grip"] * 100)
                    g = open_gripper(meas["grip"] * 100.0, grip_state, dt)
                roll_prev = roll_state["v"]
                q_des["gripper"] = 100.0 - g if ee.GRIPPER_INVERT else g
                cmd = q_des
                for j in at.JOINTS:
                    step = args.max_step * (2.5 if j == "gripper" else 1.0)
                    goal[j] += float(np.clip(q_des[j] - goal[j], -step, step))
                if robot:
                    robot.send_action({f"{j}.pos": v for j, v in goal.items()})
                else:
                    sim_q = dict(goal)

            try:
                actual = read_robot()
            except Exception as e:
                print("[robot] 위치 읽기 실패:", e)

            raw_frame = color.copy()
            if depth is not None:     # 깊이 0~2m 컬러 (깊이 없는 픽셀 검정), 화면처럼 좌우 반전
                dvis = cv2.applyColorMap(cv2.convertScaleAbs(np.clip(depth, 0, 2.0), alpha=255 / 2.0), cv2.COLORMAP_JET)
                dvis[depth <= 0] = 0
                dvis = cv2.flip(dvis, 1)
            else:
                dvis = np.zeros_like(color)
                cv2.putText(dvis, "DEPTH STALE", (20, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
            if rec_dir is not None:
                if rec_video is None:
                    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
                    rec_video = cv2.VideoWriter(str(rec_dir / "video.avi"), fourcc, 20, (w, h))
                    rec_depth = cv2.VideoWriter(str(rec_dir / "depth.avi"), fourcc, 20, (w, h))
                rec_video.write(cv2.flip(raw_frame, 1))
                rec_depth.write(dvis)
                if raw_depth is not None and depth is not None:
                    raw_depth.put(rec_idx, depth)
                rec_idx += 1
            at.draw(color, pose_img, hand_img)
            view = cv2.flip(color, 1)
            view[h - h // 4:, w - w // 4:] = cv2.resize(dvis, (w // 4, h // 4))
            fps_n += 1
            if now - fps_t > 1:
                fps, fps_n, fps_t = fps_n / (now - fps_t), 0, now
            t_rel = now - t0
            history.append((t_rel, {"target": dict(cmd), "actual": dict(actual)}))
            while history and t_rel - history[0][0] > at.PLOT_SECONDS:
                history.pop(0)
            if log:
                log.write(t_rel, engaged, tracking, hand_log, cmd, goal if engaged else {}, actual, raw_log)
            big = cv2.resize(view, (int(720 * w / h), 720))    # 비율 유지 (640x480 -> 960x720)
            at.draw_panel(big, {}, {"_": 0}, cmd, engaged, True, f"{status} | {fps:.0f}fps{'' if robot else ' | SIM'}", actual)
            tipa = kin.fk(actual, ee.IK_POINT)[:3, 3]
            ee.draw_info(big, [f"wrist actual (cm): x{tipa[0]*100:6.1f} y{tipa[1]*100:6.1f} z{tipa[2]*100:6.1f}",
                               f"axes: {axes_label}",
                               up_label,
                               f"depth stale {cam.n_stale / max(cam.n_read, 1) * 100:.0f}% of frames"
                               f" ({cam.mode[2]}x{cam.mode[3]}@{cam.mode[4]})",
                               f"pitch {'LOCK' if pitch_lock is not None else 'follow'} (p) | roll {'LOCK' if roll_lock is not None else 'follow'} (r)"
                               f" [{args.roll}] | grip {args.grip}"
                               + (f" {'OPEN' if grip_state.get('open') else 'CLOSED'}" if args.grip == "pinch" and grip_state else ""),
                               "SPACE: engage" if not engaged else f"IK error {ik_err * 100:.1f}cm"])
            at.draw_plots(big, history, lim)
            cv2.imshow("SO-101 RealSense teleop", big)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("f") and args.ego:
                print("[axes] --ego에서는 'f'를 안 씀 (로봇 앞 = 카메라 쪽 고정)")
            elif key == ord("f") and pose_img is not None and hand_img is not None and depth is not None:
                sh = cam.point(depth, pose_img[at.R_SHOULDER].x * w, pose_img[at.R_SHOULDER].y * h, win=6)
                wr = cam.point(depth, hand_img[0].x * w, hand_img[0].y * h)
                if sh is not None and wr is not None:
                    v = wr - sh
                    v = v - np.dot(v, up_ax) * up_ax
                    if np.linalg.norm(v) > 0.2:
                        fwd_ax = at.unit(v)
                        M = axes_matrix(fwd_ax, up_ax)
                        AXES_PATH.write_text(json.dumps({"fwd": fwd_ax.tolist(), "up": up_ax.tolist()}, indent=1))
                        print(f"[axes] 로봇 앞 방향 등록: 카메라좌표 {np.round(fwd_ax, 2)} (어깨->손목 {np.linalg.norm(wr - sh) * 100:.0f}cm)")
                        ref, ref_buf, axes_label = None, [], "calibrated (f)"
                    else:
                        print("[axes] 팔을 로봇 쪽으로 더 쭉 뻗고 다시 f (어깨-손목 수평거리 20cm 이상 필요)")
                else:
                    print("[axes] 어깨/손목 깊이를 못 읽음 - 카메라에서 30cm 이상 떨어져서 다시")
            if key in (ord("1"), ord("2"), ord("3")):
                cdir = at.HERE / "captures"
                cdir.mkdir(exist_ok=True)
                n = "rs_" + chr(key)
                cv2.imwrite(str(cdir / f"{n}.jpg"), cv2.flip(raw_frame, 1))
                cv2.imwrite(str(cdir / f"{n}_view.jpg"), big)
                (cdir / f"{n}.json").write_text(json.dumps({"time": time.strftime("%H:%M:%S"), "raw": raw_log, "hand_log": hand_log,
                                                            "robot_target": cmd, "robot_actual": actual}, indent=1, default=float),
                                                encoding="utf-8")
                print(f"[capture {n}] 저장")
            if key == ord("p"):
                pitch_lock = None if pitch_lock is not None else kin.gripper_pitch_roll(goal)[0]
                print("[pitch]", "고정" if pitch_lock is not None else "따라가기")
            if key == ord("r"):
                roll_lock = None if roll_lock is not None else float(goal["wrist_roll"])
                print("[roll]", "고정" if roll_lock is not None else "따라가기")
            if key in (ord("c"), ord("h")) and engaged:
                # 중간 재조정. c: 로봇은 그 자리, 지금 손 위치를 지금 로봇 자세에 다시 맞춤 / h: 시작 자세로 보낸 뒤 다시 맞춤
                ref, ref_buf = None, []
                f_pos.reset(); f_pitch.reset()
                pitch_cmd = {"v": None, "t": 0.0}
                pos_state = {"v": None, "bad": 0}
                go_home = key == ord("h")
                print("[recal]", "시작 자세로 보낸 뒤 기준 다시 잡음" if go_home else "지금 자세에서 기준 다시 잡음 (손 잠깐 멈춤)")
            if key == ord(" "):
                engaged = not engaged
                ref, ref_buf = None, []
                f_pos.reset()
                f_pitch.reset()
                pitch_cmd = {"v": None, "t": 0.0}
                pos_state = {"v": None, "bad": 0}
                if engaged:
                    goal = read_robot()
                    go_home = True
                print("[clutch]", "연결" if engaged else "해제 (로봇은 그 자리 유지)")
    finally:
        cam.stop()
        cv2.destroyAllWindows()
        pose.close()
        hands.close()
        if log:
            log.close()
        if rec_video is not None:
            rec_video.release()
            rec_depth.release()
        if raw_depth is not None:
            raw_depth.close()
        if robot:
            robot.disconnect()


if __name__ == "__main__":
    main()
