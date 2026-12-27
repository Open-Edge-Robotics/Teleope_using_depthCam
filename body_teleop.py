"""RealSense(D435i) 몸 기준 텔레옵: 사람마다/자리마다 조정할 값 없이 SO-101 조종.

rs_teleop.py와 다른 점 (사용자가 맞춰 줄 것을 없앰):
  1 손 측정   : 손바닥 점 5개만 쓰지 않고, 손 21점의 깊이 중 가장 가까운 무리를 손까지 거리로 씀
                (배경과 몸은 걸러짐). 주먹을 쥐어 손바닥이 가려져도 안 튐.
                깊이를 못 읽으면 거리만 직전 값으로 두고(최대 2초) 화면 위치는 계속 따라감.
  2 몸 기준   : 양 어깨 깊이를 손/아래팔에 가려진 픽셀은 빼고 읽음. 로봇 앞 = 어깨선과 '위'에 수직인 방향
                -> --ego, 'f' 등록, --camera-ref 불필요. 카메라는 앞쪽 아무 데나.
  3 매핑      : 팔 길이를 실행 중에 재서 (손 - 어깨) / 팔 길이 를 로봇 팔 길이에 대응 (절대 매핑).
                같은 자세 = 같은 로봇 자세 -> 기준 다시 잡기(c/h) 불필요, 사람이 바뀌어도 그대로.
                4번은 손등이 향한 위아래 각 (--wrist-rel: 아래팔 대비 손목 꺾임), 5번은 팔뚝 회전각 = 사람 관절각 그대로.
  4 그리퍼    : 손 펴짐 비율(손 크기와 무관)의 최근 분포로 주먹/편 손 기준을 스스로 잡음 (hand_measure.py 불필요).
  5 필터      : 측정 신뢰도(깊이가 맞은 점 수)로 잡음 크기를 정하는 칼만 필터 + 통계적 튐 거르기,
                로봇 손목 속도 제한.
  6 자동 연결 : 손을 1초 가만히 두면 연결(천천히 따라감), 손을 놓치면 그 자리 정지, 3초 놓치면 해제.
                일시정지/해제(대기) 중에는 로봇이 프로그램 시작 때 자세로 천천히 돌아감.
                연결 순간에는 로봇이 지금 자세에서 시작하고, 손이 움직인 만큼 절대 매핑으로 서서히 옮겨 감.

실행:
  python body_teleop.py            # 미리보기 (가상 로봇)
  python body_teleop.py --robot    # 실제 로봇
  python body_teleop.py --robot --space-start   # SPACE를 눌러야 연결 대기 (시작할 때, 3초 놓쳐 해제된 뒤)
  python body_teleop.py --robot --wrist-rel     # 4번: 팔뚝 대비 손목 꺾임 (기본: 손등 방향 = 그리퍼 방향)
  python body_teleop.py --robot --robot-cam 1   # 로봇 손목 카메라도 표시 (탭 클릭 또는 1/2/3 키: 뎁스/로봇/둘 다)
키: SPACE = 일시정지/재개 (안전용), q/ESC = 종료, F11 = 전체 화면 <-> 창 (화면은 창 크기에 맞춰 자동 배치)
재생 평가: python replay_eval.py
"""
import argparse
import collections
import threading
import time

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

import arm_teleop as at
import ee_teleop as ee
import rs_teleop as rt
from hand_measure import hand_metrics
from so101_kin import SO101Kinematics

# ---- 로봇 고정값 (사람과 무관) ----
ROBOT_SH = (0.069, 0.117)        # 로봇 어깨관절: 받침대 축에서 거리, 높이 (m, FK)
ROBOT_REACH = 0.245              # 어깨관절 -> 손목점 최대 거리 (m)
# 정규화 높이 기준: 사람 손이 어깨보다 팔 길이의 이만큼 아래일 때 = 로봇 어깨 높이.
# 편한 자세(손이 가슴~배 높이)가 로봇 작업 높이(책상 위)에 오도록.
UP_OFFSET = 0.3
PAN_MIN_HORIZONTAL = 0.15        # 손의 수평 거리가 팔 길이의 15% 미만(팔을 수직으로)이면 1번 유지
TARGET_SPEED = 0.6               # 로봇 손목점 목표의 최대 속도 (m/s)

# ---- 사람 값의 초기 추정 (실행 중에 측정값으로 대체) ----
ARM_LEN_DEFAULT = 0.60           # 어깨 -> 손바닥 중심 (m)
ARM_LEN_RANGE = (0.45, 0.80)
GRIP_PRIOR = (0.86, 1.75)        # 손 펴짐(손끝/뿌리 거리비) 주먹, 편 손 기본값 (ee_teleop 기본값과 같음)

# ---- 측정/필터 ----
PALM = [0, 5, 9, 13, 17]
BEHIND_BODY = 0.25               # 손이 어깨보다 이만큼 넘게 멀면 배경을 읽은 것
STILL_SPAN, STILL_SEC = 0.05, 1.0   # 자동 연결: 1초 동안 손이 5cm 안에 머묾
STILL_MIN_N = 5                  # 그 1초 동안 손 측정 최소 개수 (10이면 10fps 밑에서는 연결이 안 됨)
HOLD_SEC, RELEASE_SEC = 0.4, 3.0    # 손 놓침: 0.4초 -> 정지, 3초 -> 해제
RAMP_SEC = 1.5                   # 연결 직후 이 시간 동안 천천히
# 보내기 직전 관절 명령 필터 (도 단위). min_cutoff(Hz): 손이 멈췄을 때 거르는 정도 (작을수록 강함),
# beta(Hz per 도/초): 빨리 움직일수록 cutoff를 올려 지연을 줄임. 데드밴드: 이보다 작은 변화는 보내지 않음.
# 녹화 2개를 재생해 정한 값: 분당 방향 바뀜 팔 5~7 -> 1~2번, 4번 11 -> 4, 5번 5 -> 2,
# 지연 p95 팔 +1~2도, 손목은 이동 한도를 1.5배로 올려 오히려 줄어듦 (4번 28.7 -> 22.7도). 그리퍼는 거르면 오히려
# 방향 바뀜이 늘어 거르지 않음 (cutoff 30Hz = 사실상 그대로) + 데드밴드만.
CMD_FILTER = True
CMD_MIN_CUTOFF = {"shoulder_pan": 1.0, "shoulder_lift": 1.0, "elbow_flex": 1.0, "wrist_flex": 0.3, "wrist_roll": 0.25,
                  "gripper": 30.0}
CMD_BETA = {"shoulder_pan": 0.03, "shoulder_lift": 0.03, "elbow_flex": 0.03, "wrist_flex": 0.02, "wrist_roll": 0.02,
            "gripper": 0.0}
CMD_DEADBAND = {"shoulder_pan": 0.3, "shoulder_lift": 0.3, "elbow_flex": 0.3, "wrist_flex": 1.0, "wrist_roll": 1.5,
                "gripper": 2.0}
# 프레임당 이동 한도 = max_step x 이 값. 손목은 팔보다 빨리 바뀌어 같은 한도면 p95 28~34도 뒤처졌음.
STEP_MULT = {"wrist_flex": 1.5, "wrist_roll": 1.5, "gripper": 2.5}
ROLL_CMD_MAX = 120.0             # 5번 명령 한도(도). 옆으로 집기는 ±90이면 충분, 측정이 뒤집혀도 반 바퀴 넘게 돌지 않게
SPACE_HOLD_SEC = 0.6             # 직전 SPACE 입력에서 이 시간 안의 SPACE는 누르고 있는 것(키 자동 반복)으로 보고 무시
CLUTCH_DECAY_M = 0.06            # 연결 순간 맞춘 차이: 연결 지점에서 로봇 목표가 6cm 더 멀어질 때마다 1/e (사람 손 약 15cm)
CLUTCH_DEAD_M = 0.01             # 연결 지점에서 1cm 안(손을 멈추고 있을 때 흔들림)은 줄이지 않음
CLUTCH_END_K = 0.08              # 차이가 처음의 8% 밑이면 끝 (연결 지점에서 로봇 목표 약 16cm, 사람 손 약 40cm)
ELBOW_HOLD_SEC = 2.0             # 팔꿈치 깊이를 못 읽으면 이 시간 동안 마지막 '손목 대비 팔꿈치 깊이 차'로 대신
IK_JOINTS_CHECK = ("shoulder_pan", "shoulder_lift", "elbow_flex")
IK_MID_SEED = {"shoulder_pan": 0.0, "shoulder_lift": -20.0, "elbow_flex": 40.0}   # ee_teleop.HOME_Q 팔 부분
IK_RETRY_ERR = 0.01              # IK 오차가 이보다 크면 다른 시작 자세에서도 풂 (m)
IK_LIMIT_PENALTY = 0.01          # 관절 한계에 붙은 해는 오차 1cm만큼 불리하게


def mp_base_options(path):
    """MediaPipe 모델 옵션. 환경변수 MP_DELEGATE=gpu면 GPU (리눅스 + GPU 드라이버. 실패하면 CPU로), 기본 CPU."""
    import os
    if os.environ.get("MP_DELEGATE", "").lower() == "gpu":
        try:
            opt = BaseOptions(model_asset_path=str(path), delegate=BaseOptions.Delegate.GPU)
            if "hand" in str(path):                          # GPU로 실제로 열리는지 미리 확인
                vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(base_options=opt)).close()
            print(f"[mediapipe] GPU: {path}")
            return opt
        except Exception as e:
            print(f"[mediapipe] GPU 실패 -> CPU ({e})")
    return BaseOptions(model_asset_path=str(path))


def unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else v


def hand_to_target(n, az_prev=None):
    """몸 기준 손 위치 n = (앞, 왼쪽, 위) / 팔 길이 -> 로봇 손목점 목표 (base 좌표 m)와 1번 각(rad).
    수평 거리는 로봇 어깨관절에서의 거리로, 높이는 UP_OFFSET만큼 올려서, 방향은 그대로."""
    hr = float(np.hypot(n[0], n[1]))
    az = az_prev
    if hr > PAN_MIN_HORIZONTAL or az is None:
        az = float(np.arctan2(n[1], max(n[0], 0.05)))
    rad, z = rt.clamp_cyl(ROBOT_SH[0] + ROBOT_REACH * hr, ROBOT_SH[1] + ROBOT_REACH * (n[2] + UP_OFFSET))
    return np.array([rad * np.cos(az), rad * np.sin(az), z]), az


class BodyPronation(rt.Pronation):
    """팔뚝 축 둘레 손바닥 회전각(도). 0/부호는 rs_teleop.Pronation과 같음 (팔뚝이 수평이면 손바닥 아래 = 0,
    오른손 악수 자세 = +90). 기준 방향만 다름: '아래'를 몸 앞(수평) -> 팔뚝 방향으로 가장 짧게 돌린 만큼 같이 돌린 것.
    팔뚝이 수평이면 그냥 아래, 팔뚝을 세우면(손을 들어 올림) 몸 앞 = 0 (수평 자세를 그대로 들어 올린 것).
    rs_teleop.Pronation은 팔뚝이 수직이면 팔꿈치 평면 기준 + 다른 자세에서 학습한 보정값을 써서, 보정값이 없으면
    멈추고(None) 있으면 자세에 따라 수십~백여 도 밀림 -> 손을 들어 올린 채 돌려도 5번이 안 돌거나 엉뚱하게 돎
    (5번 목표가 + 쪽으로는 대부분 15도 안). 팔뚝이 몸 쪽(뒤)을 향할 때만 기준이 없음."""

    JUMP_DEG, JUMP_FRAMES, MAX_DEG = 60.0, 8, 200.0

    def __init__(self):
        super().__init__()
        self.fwd = None                  # 몸 앞 (카메라 좌표 단위벡터), 매 프레임 넣어 줌

    def __call__(self, E, W, S, n, up):
        """rs_teleop.Pronation.__call__과 같되 튐 기준 100 -> 60도, 누적 한도 270 -> 200도.
        예: -55 -> 42 -> 99도로 한 프레임에 97도씩 뒤집힌 값이 100도 기준을 통과해
        270도까지 쌓였고 5번이 -168도까지 돌았음 (사람 손목은 그만큼 못 돎)."""
        phi = self._raw(E, W, S, n, up)
        if phi is None:
            return None
        if self.last is not None and abs(at.wrap180(phi - self.last)) > self.JUMP_DEG and self.bad < self.JUMP_FRAMES:
            self.bad += 1
            return None
        if self.last is not None:
            phi = self.last + at.wrap180(phi - self.last)
            if abs(phi) > self.MAX_DEG:
                phi = at.wrap180(phi)
        self.last, self.bad = phi, 0
        return phi

    def _raw(self, E, W, S, n, up):
        if self.fwd is None:
            return None
        a = unit(W - E)
        nperp = n - np.dot(n, a) * a
        if np.linalg.norm(nperp) < 0.3 * np.linalg.norm(n):
            return None
        nperp = unit(nperp)
        up = unit(up)
        f = self.fwd - np.dot(self.fwd, up) * up
        if np.linalg.norm(f) < 1e-6:
            return None
        f = unit(f)
        v, c = np.cross(f, a), float(np.dot(f, a))
        if c < -0.7:                     # 팔뚝이 몸 쪽(뒤)을 향함: 가장 짧은 회전이 불안정
            return None
        down = -up
        ref = down * c + np.cross(v, down) + v * np.dot(v, down) / (1.0 + c)   # f -> a 회전을 down에 적용
        ref = ref - np.dot(ref, a) * a
        if np.linalg.norm(ref) < 1e-6:
            return None
        return rt._signed_angle(unit(ref), nperp, a)


class Depth3D:
    """컬러에 정렬된 깊이 -> 3D (카메라 좌표 m: x 오른쪽, y 아래, z 앞). 실시간/재생 공용."""

    def __init__(self, fx, fy, ppx, ppy, w, h):
        self.fx, self.fy, self.ppx, self.ppy, self.w, self.h = fx, fy, ppx, ppy, w, h
        self.K = np.array([[fx, 0, ppx], [0, fy, ppy], [0, 0, 1.0]])

    @classmethod
    def from_rs(cls, intr):
        return cls(intr.fx, intr.fy, intr.ppx, intr.ppy, intr.width, intr.height)

    def deproject(self, u, v, z):
        return np.array([(u - self.ppx) / self.fx * z, (v - self.ppy) / self.fy * z, z])

    def sample(self, depth, u, v, win=3, q=30, keep=None, min_valid=3):
        """(u, v) 주변 유효 깊이의 q 백분위로 3D 점. keep(us, vs) -> bool 배열로 가려진 픽셀 제외."""
        if depth is None:
            return None
        h, w = depth.shape
        ui, vi = int(round(u)), int(round(v))
        if not (0 <= ui < w and 0 <= vi < h):
            return None
        u0, u1, v0, v1 = max(ui - win, 0), min(ui + win + 1, w), max(vi - win, 0), min(vi + win + 1, h)
        patch = depth[v0:v1, u0:u1]
        ok = (patch > 0.15) & (patch < 3.0)
        if keep is not None:
            vs, us = np.mgrid[v0:v1, u0:u1]
            ok &= keep(us, vs)
        valid = patch[ok]
        if valid.size < min_valid:
            return None
        return self.deproject(u, v, float(np.percentile(valid, q)))


# ---------------------------------------------------------------- 1. 손 측정
class HandFit:
    """손 21점 전체의 깊이로 손까지 거리를 정함: 4cm 간격으로 묶은 무리 중 4점 이상인 가장 가까운 무리 = 손.
    배경/몸은 손 뒤에 있으므로 걸러지고, 주먹을 쥐면 손가락이 손바닥 앞에 와서 오히려 잘 잡힘
    (손바닥 점 5개만 쓰던 rs_teleop은 쥘 때 손바닥이 가려져 배경을 읽었음).
    MediaPipe 손 모델(PnP)로 거리를 정하는 방법은 쥐고 펼 때 모델 깊이가 ±30% 흔들려 버림.
    깊이를 못 읽으면 거리만 직전 값으로 두고 화면 위치는 계속 따라감 (신뢰도 낮춤)."""

    GAP, MIN_PTS, HOLD_Z_SEC = 0.04, 4, 2.0

    def __init__(self, cam):
        self.cam = cam
        self.z_last, self.t_last = None, -1e9
        self.s_hand = None            # (이전 방식 호환용, 안 씀)

    def __call__(self, depth, hand_img, hw, now=0.0):
        cam = self.cam
        uv = np.array([[p.x * cam.w, p.y * cam.h] for p in hand_img])
        zs = []
        if depth is not None:
            for i in range(21):
                d = cam.sample(depth, *uv[i], win=2, q=30)
                if d is not None:
                    zs.append(d[2])
        n_vis, n_in, z_h = len(zs), 0, None
        if n_vis >= self.MIN_PTS:
            zs = np.sort(zs)
            groups, start = [], 0
            for k in range(1, len(zs) + 1):
                if k == len(zs) or zs[k] - zs[k - 1] > self.GAP:
                    groups.append(zs[start:k])
                    start = k
            groups = [g for g in groups if len(g) >= self.MIN_PTS]
            if groups:
                g = groups[0]                                  # 가장 가까운 무리
                z_h, n_in = float(np.median(g)), len(g)
        if z_h is not None:
            q, src = min(1.0, n_in / 10.0), "depth"
            self.z_last, self.t_last = z_h, now
        elif self.z_last is not None and now - self.t_last < self.HOLD_Z_SEC:
            z_h, q, src = self.z_last, 0.35, "hold-z"
        else:
            return None
        P = np.array([cam.deproject(u, v, z_h) for u, v in uv])
        return {"P": P, "palm": P[PALM].mean(axis=0), "wrist": P[0], "q": q, "src": src, "z": z_h,
                "inliers": n_in, "visible": n_vis, "uv": uv}


# ---------------------------------------------------------------- 2. 몸 기준
def occluder_mask(hand_uv, elbow_px, wrist_px, shoulder_w_px):
    """손(경계 상자 +15%)과 아래팔(팔꿈치-손목 선분, 굵기 = 어깨 폭의 15%)에 해당하는 픽셀을 뺄 keep 함수."""
    lo, hi = hand_uv.min(axis=0), hand_uv.max(axis=0)
    pad = 0.15 * (hi - lo) + 4
    lo, hi = lo - pad, hi + pad
    r = 0.15 * shoulder_w_px

    def keep(us, vs):
        out = ~((us >= lo[0]) & (us <= hi[0]) & (vs >= lo[1]) & (vs <= hi[1]))
        if elbow_px is not None and wrist_px is not None:
            a, b = np.asarray(elbow_px), np.asarray(wrist_px)
            ab = b - a
            t = np.clip(((us - a[0]) * ab[0] + (vs - a[1]) * ab[1]) / (ab @ ab + 1e-9), 0, 1)
            d = np.hypot(us - (a[0] + t * ab[0]), vs - (a[1] + t * ab[1]))
            out &= d > r
        return out
    return keep


class Torso:
    """몸 좌표계 (앞, 왼쪽, 위)와 원점(오른쪽 어깨).

    깊이는 어깨 끝이 아니라 가슴 안쪽 두 점에서 읽음 (어깨 랜드마크는 몸 윤곽선 근처라 깊이 창에 배경이 섞여
    20~40cm씩 튐). 오른쪽 어깨(원점)는 두 점에서 기하적으로 계산.
    오른손/아래팔이 몸통 앞에 있는 프레임은 쓰지 않음 (팔이 가슴을 가려 깊이가 당겨짐).

    원점 = 최근 10초 깨끗한 측정의 중앙값. 몸 방향 = 최근 30초 중앙값이되, 흩어짐(MAD)이 10도를 넘거나 35도를
    넘으면 0(카메라 정면)으로 둠. 같은 사람의 연결 순간 몸 방향이 -26/+18/+52도로 나오던 세션처럼 몸 방향을
    믿을 수 없는 경우가 있어서 (깊이, Pose 3D 어느 쪽으로 재도 프레임별 표준편차 33~42도).
    연결 중(lock)에는 몸 방향과 원점을 고정 (연결 중 따라가기는 깊이 흔들림 20~49cm를 그대로 옮겨서 뺐음)."""

    # 가슴점: 각 어깨에서 어깨 폭의 INNER만큼 안쪽, DOWN만큼 아래
    INNER, DOWN = 0.3, 0.15
    WIDTH_RANGE, DEPTH_DIFF = (0.08, 0.25), 0.12      # 가슴 두 점 사이 (어깨 폭의 40% = 약 0.1~0.2m)
    POS_SEC, YAW_SEC, YAW_MAD, YAW_MAX = 10.0, 30.0, 10.0, 35.0

    def __init__(self, cam, up):
        self.cam, self.up = cam, unit(np.asarray(up, float))
        self.pairs = collections.deque()          # (t, L, R, yaw) 깨끗하고 일관된 가슴점 측정
        self.est = None                           # (L, R) 현재 추정
        self.yaw, self.yaw_ok = 0.0, False
        self.locked = None                        # 연결 중: {"origin", "F"}
        self.n_rejected = 0

    @classmethod
    def chest_points_px(cls, Ls, Rs):
        Ls, Rs = np.asarray(Ls, float), np.asarray(Rs, float)
        w = np.linalg.norm(Ls - Rs)
        down = np.array([0.0, cls.DOWN * w])               # 화면 아래 (카메라를 크게 기울이지 않는 한 몸 아래)
        return Ls + cls.INNER * (Rs - Ls) + down, Rs + cls.INNER * (Ls - Rs) + down

    @staticmethod
    def hand_over_torso(Ls, Rs, wrist_px):
        """오른손목이 화면에서 몸통(어깨 사이, 어깨에서 아래로 어깨 폭만큼) 앞에 있으면 True."""
        if wrist_px is None:
            return False
        Ls, Rs, wr = np.asarray(Ls), np.asarray(Rs), np.asarray(wrist_px)
        W = np.linalg.norm(Ls - Rs)
        return (min(Ls[0], Rs[0]) - 0.1 * W < wr[0] < max(Ls[0], Rs[0]) + 0.1 * W
                and min(Ls[1], Rs[1]) - 0.2 * W < wr[1] < max(Ls[1], Rs[1]) + 1.0 * W)

    def update(self, depth, pose_img, keep, now, wrist_px=None):
        cam = self.cam
        Ls = (pose_img[at.L_SHOULDER].x * cam.w, pose_img[at.L_SHOULDER].y * cam.h)
        Rs = (pose_img[at.R_SHOULDER].x * cam.w, pose_img[at.R_SHOULDER].y * cam.h)
        if self.locked is not None or self.hand_over_torso(Ls, Rs, wrist_px):
            return self.observe(None, None, now)
        cL, cR = self.chest_points_px(Ls, Rs)
        win = int(max(3, 0.06 * np.hypot(Ls[0] - Rs[0], Ls[1] - Rs[1])))
        mv = max(6, win * win // 3)
        pL = cam.sample(depth, *cL, win=win, q=50, keep=keep, min_valid=mv)
        pR = cam.sample(depth, *cR, win=win, q=50, keep=keep, min_valid=mv)
        # 한쪽 가슴점을 못 읽으면(가려짐/화면 밖) 반대쪽 깊이를 빌림 = 카메라를 정면으로 본다고 가정
        if pL is None and pR is not None:
            pL = cam.deproject(*cL, pR[2])
        elif pR is None and pL is not None:
            pR = cam.deproject(*cR, pL[2])
        return self.observe(pL, pR, now)

    def _yaw_of(self, L, R):
        left = L - R
        left = left - np.dot(left, self.up) * self.up
        fwd = np.cross(unit(left), self.up)
        return float(np.degrees(np.arctan2(fwd[0], -fwd[2])))

    def observe(self, pL, pR, now):
        """왼쪽/오른쪽 가슴점 3D (가려졌거나 쓰지 않는 프레임이면 None). 반환: 일관되지 않아 버렸으면 True."""
        if self.locked is not None:
            return False
        rejected = False
        if pL is not None and pR is not None:
            d = pL - pR
            if self.WIDTH_RANGE[0] < np.linalg.norm(d) < self.WIDTH_RANGE[1] and abs(d[2]) < self.DEPTH_DIFF:
                self.pairs.append((now, pL, pR, self._yaw_of(pL, pR)))
            else:
                self.n_rejected += 1
                rejected = True
        while self.pairs and now - self.pairs[0][0] > self.YAW_SEC:
            self.pairs.popleft()
        recent = [p for p in self.pairs if now - p[0] <= self.POS_SEC]
        if len(recent) >= 10:
            self.est = (np.median([p[1] for p in recent], axis=0), np.median([p[2] for p in recent], axis=0))
        if len(self.pairs) >= 10:
            y = np.array([p[3] for p in self.pairs])
            med = float(np.median(y))
            self.yaw_ok = float(np.median(np.abs(y - med))) < self.YAW_MAD and abs(med) < self.YAW_MAX
            self.yaw = med if self.yaw_ok else 0.0
        return rejected

    def lock(self):
        if self.est is not None:
            self.locked = {"origin": self._shoulder(*self.est), "F": self._frame()}

    def unlock(self):
        self.locked = None

    @property
    def ready(self):
        return self.est is not None

    def _frame(self):
        """행: 몸 기준 앞, 왼쪽, 위 (카메라 좌표 단위벡터). 앞 = 카메라 쪽(-z)을 '위' 축으로 yaw만큼 돌린 방향."""
        cam_fwd = np.array([0.0, 0.0, -1.0])
        cam_fwd = unit(cam_fwd - np.dot(cam_fwd, self.up) * self.up)
        a = np.radians(self.yaw)
        # yaw > 0: 몸 앞이 카메라 x+ 쪽 (_yaw_of와 같은 정의)
        right = np.array([1.0, 0.0, 0.0]) - self.up[0] * self.up
        fwd = unit(np.cos(a) * cam_fwd + np.sin(a) * unit(right))
        fwd = unit(fwd - np.dot(fwd, self.up) * self.up)
        left = np.cross(self.up, fwd)
        return np.stack([fwd, left, self.up])

    def frame(self):
        return self.locked["F"] if self.locked else self._frame()

    def _shoulder(self, L, R):
        """가슴 두 점 -> 오른쪽 어깨: 두 점 사이 = 어깨 폭의 (1 - 2 INNER), 어깨는 오른쪽 점에서 INNER 바깥, DOWN 위."""
        span = R - L
        w = np.linalg.norm(span) / (1 - 2 * self.INNER)
        return R + span / np.linalg.norm(span) * self.INNER * w + self.up * self.DOWN * w

    @property
    def origin(self):
        return self.locked["origin"] if self.locked else self._shoulder(*self.est)

    def width_px(self, pose_img):
        return abs(pose_img[at.L_SHOULDER].x - pose_img[at.R_SHOULDER].x) * self.cam.w

    @property
    def v(self):                       # 표시/점검용
        if self.est is None:
            return {"L": None, "R": None}
        return {"L": self.est[0], "R": self.origin, "chestL": self.est[0], "chestR": self.est[1]}


# ---------------------------------------------------------------- 3. 사람 치수
class ArmLength:
    """어깨 -> 팔꿈치 -> 손바닥 중심 길이 (m): 세 점이 모두 가려지지 않았을 때만 모아 중앙값.
    표본이 적을 때는 기본값 쪽으로 당김."""

    def __init__(self):
        self.hist = collections.deque(maxlen=600)

    def add(self, S, E, H):
        a, b = np.linalg.norm(E - S), np.linalg.norm(H - E)
        if 0.18 < a < 0.45 and 0.18 < b < 0.50:
            self.hist.append(a + b)

    @property
    def value(self):
        n = len(self.hist)
        if n == 0:
            return ARM_LEN_DEFAULT
        m = float(np.median(self.hist))
        return float(np.clip((n * m + 30 * ARM_LEN_DEFAULT) / (n + 30), *ARM_LEN_RANGE))


# ---------------------------------------------------------------- 4. 그리퍼
class GripNorm:
    """손 펴짐(검지~새끼 손끝/뿌리 거리비, 손 크기와 무관)을 최근 45초 분포로 0~1에 맞춤.
    하위 5% = 주먹, 상위 95% = 편 손. 분포가 좁으면(아직 쥐었다 펴지 않음) 기본값 사용.
    기본값보다 '덜 쥔 주먹'/'덜 편 손'으로 기준이 무너지지 않게 범위 제한. 열기/닫기 히스테리시스."""

    def __init__(self):
        self.hist = collections.deque()
        self.lo, self.hi = GRIP_PRIOR
        self.closed = True
        self.t_fit = 0.0

    def __call__(self, openness, now, reliable):
        if reliable:
            self.hist.append((now, openness))
        while self.hist and now - self.hist[0][0] > 45.0:
            self.hist.popleft()
        if now - self.t_fit > 0.5 and len(self.hist) >= 150:
            self.t_fit = now
            o = np.array([x for _, x in self.hist])
            p5, p95 = np.percentile(o, [5, 95])
            if p95 - p5 >= 0.35:
                self.lo = float(np.clip(p5, GRIP_PRIOR[0] - 0.2, GRIP_PRIOR[0] + 0.25))
                self.hi = float(np.clip(p95, max(self.lo + 0.35, GRIP_PRIOR[1] - 0.4), GRIP_PRIOR[1] + 0.3))
        g = float(np.clip((openness - self.lo) / (self.hi - self.lo), 0, 1))
        if self.closed and g > 0.30:
            self.closed = False
        elif not self.closed and g < 0.12:
            self.closed = True
        return 0.0 if self.closed else g


# ---------------------------------------------------------------- 5. 필터
class QKalman:
    """등속 칼만 (3D). 측정 잡음 = (sigma0 / 신뢰도)^2. 예측과 통계적으로 너무 먼 측정은 버리되,
    좋은 측정이 0.35초 넘게 계속 버려지면 실제 움직임으로 보고 다시 시작. 측정이 없으면 속도를 줄여 가며 예측."""

    def __init__(self, sigma0=0.008, accel=1.5, gate=16.0):
        self.sigma0, self.accel, self.gate = sigma0, accel, gate
        self.reset()

    def reset(self):
        self.x = self.P = self.t = None
        self.out_since = None
        self.rejected = 0

    def __call__(self, p, q, t):
        if self.x is None:
            if p is None:
                return None
            self.x, self.P, self.t = np.r_[p, np.zeros(3)], np.eye(6) * 1e-3, t
            return self.x[:3].copy()
        dt = float(np.clip(t - self.t, 1e-3, 0.2))
        self.t = t
        F = np.eye(6)
        F[:3, 3:] = np.eye(3) * dt
        G = np.r_[np.eye(3) * dt ** 2 / 2, np.eye(3) * dt]
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + G @ G.T * self.accel ** 2
        if p is None or q <= 0:
            self.x[3:] *= 0.8                 # 측정 없을 때 미끄러지지 않게
            return self.x[:3].copy()
        H = np.c_[np.eye(3), np.zeros((3, 3))]
        S = H @ self.P @ H.T + np.eye(3) * (self.sigma0 / max(q, 0.05)) ** 2
        y = p - H @ self.x
        if y @ np.linalg.solve(S, y) > self.gate:
            self.rejected += 1
            self.out_since = self.out_since or t
            if q > 0.5 and t - self.out_since > 0.35:
                self.x, self.P, self.out_since = np.r_[p, np.zeros(3)], np.eye(6) * 1e-3, None
            return self.x[:3].copy()
        self.out_since = None
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(6) - K @ H) @ self.P
        return self.x[:3].copy()


# ---------------------------------------------------------------- 전체
class BodyTeleop:
    """카메라 프레임 -> 로봇 목표 관절. 실시간(main)과 재생 평가(replay_eval.py)가 같은 코드를 씀."""

    def __init__(self, cam, up, kin, limits, start_q, max_step=3.0, models_dir=at.HERE / "models", space_start=False,
                 home_q=None, wrist_abs=False):
        """space_start: 일시정지 상태로 시작하고, 손을 놓쳐 해제되면 다시 일시정지 (SPACE를 눌러야 연결 대기).
        home_q: 일시정지/연결 대기(IDLE) 중에 천천히 돌아갈 자세 (None이면 그 자리 유지).
        wrist_abs: 4번을 팔뚝 대비 손 각도(기본) 대신 손등 방향(손목 -> 손가락 뿌리)의 수직각 그대로."""
        self.wrist_abs = wrist_abs
        self.cam, self.kin, self.limits, self.max_step = cam, kin, limits, max_step
        self.space_start = space_start
        self.home_q = dict(home_q) if home_q is not None else None
        self.pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=mp_base_options(models_dir / "pose_landmarker_full.task"),
            running_mode=vision.RunningMode.VIDEO))
        self.hands = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=mp_base_options(models_dir / "hand_landmarker.task"),
            running_mode=vision.RunningMode.VIDEO, num_hands=2))
        self.handfit = HandFit(cam)
        self.torso = Torso(cam, up)
        self.arm = ArmLength()
        self.grip = GripNorm()
        self.kf = QKalman()
        self.f_flex = ee.OneEuro(1.0, 0.005)
        self.f_roll = ee.OneEuro(ee.MIN_CUTOFF * 1.5, ee.BETA)
        self.pron = BodyPronation()
        self.grip_state = {}
        self.goal = dict(start_q)
        self.state, self.paused = ("PAUSED", True) if space_start else ("IDLE", False)
        self.last_good, self.t_state, self.still = -1e9, 0.0, collections.deque()
        self.az, self.flex, self.roll_out, self.tgt_prev = None, 0.0, None, None
        self.last_ts, self.t_prev = -1, None
        self.prev_wrist, self.prev_wrist_t = None, -1e9
        self.ik_seeds = [dict(start_q), dict(start_q, **IK_MID_SEED)]
        self.engage_pending, self.off_q, self.q_ik, self.off_q0 = False, None, None, 1.0
        self.off_base, self.raw0, self.clutch_k = None, None, 1.0
        self.E_rel, self.E_rel_t = None, -1e9      # 팔꿈치 - 손목 (마지막으로 깊이로 잰 값), 팔꿈치 깊이를 못 읽을 때 씀
        self.hand_pitch = 0.0                      # 손등 방향 수직각 (--wrist-abs)
        self.f_cmd = ee.OneEuro(np.array([CMD_MIN_CUTOFF[j] for j in at.JOINTS]),
                                np.array([CMD_BETA[j] for j in at.JOINTS]))
        self.f_hpitch = ee.OneEuro(1.0, 0.005)

    def _set_state(self, s, now):
        if s != self.state:
            if s == "ACTIVE" and self.state in ("IDLE", "PAUSED"):
                self.torso.lock()                   # 연결 중에는 몸 방향 고정
                self.f_cmd.reset()
                self.engage_pending = True          # 이번 프레임 손 위치 = 로봇 현재 자세 (아래 매핑에서)
            elif s in ("IDLE", "PAUSED"):
                self.torso.unlock()
                self.off_q, self.q_ik, self.engage_pending = None, None, False
            self.state, self.t_state = s, now

    def _ik(self, target):
        """직전 목표 자세에서 시작한 해가 오차 IK_RETRY_ERR 초과이거나 관절 한계에 붙으면 다른 시작 자세에서도 풀어
        가장 나은 해를 고름. 직전 자세만 쓰면 팔꿈치가 한계(-83도)에 붙은 해에 갇혀 손을 못 따라감
        (예: 물건을 놓으려 팔을 오른쪽 끝까지 뻗은 뒤 연결이 끝날 때까지 2~13cm 오차로 고정)."""
        def score(q, err):
            at_lim = any(min(q[j] - self.limits[j][0], self.limits[j][1] - q[j]) < 1.0 for j in IK_JOINTS_CHECK)
            return err + (IK_LIMIT_PENALTY if at_lim else 0.0)
        seed = self.q_ik if (self.off_q is not None and self.q_ik is not None) else self.goal   # goal에는 off_q가 섞여 있음
        q, err = self.kin.ik_position(target, dict(seed), self.limits, ee.IK_POINT)
        best = (score(q, err), q, err)
        if best[0] > IK_RETRY_ERR:
            for sd in self.ik_seeds:
                q2, e2 = self.kin.ik_position(target, dict(self.goal, **{j: sd[j] for j in IK_JOINTS_CHECK}),
                                              self.limits, ee.IK_POINT)
                s2 = score(q2, e2)
                if s2 < best[0] - 0.003:
                    best = (s2, q2, e2)
        return best[1], best[2]

    def _pick_hand(self, hres, pose_wrist, now):
        """사람 오른손: Pose 오른쪽 손목과 가까운 손(화면 폭의 15% 안) 중, 직전 프레임에 고른 손목과도 가까운 것.
        양손이 가까울 때 왼손으로 바뀌는 것을 줄임 (녹화 재생: 손목이 손바닥 길이 3배 넘게 뛴 프레임 26번)."""
        best, best_s = None, None
        prev = self.prev_wrist if now - self.prev_wrist_t < 0.3 else None
        for i, lms in enumerate(hres.hand_landmarks):
            d_pose = np.hypot(lms[0].x - pose_wrist.x, lms[0].y - pose_wrist.y)
            if d_pose > 0.15:
                continue
            s = d_pose + (np.hypot(lms[0].x - prev[0], lms[0].y - prev[1]) if prev is not None else 0.0)
            if best_s is None or s < best_s:
                best, best_s = i, s
        if best is not None:
            self.prev_wrist, self.prev_wrist_t = (hres.hand_landmarks[best][0].x, hres.hand_landmarks[best][0].y), now
        return best

    def step(self, color, depth, now, actual=None):
        """color: BGR (좌우 반전 안 된 원본), depth: m (컬러에 정렬) 또는 None, now: 초.
        반환 dict: goal(보낼 관절), q_des, state, 디버그 값."""
        cam = self.cam
        dt = 1 / 25 if self.t_prev is None else float(np.clip(now - self.t_prev, 1e-3, 0.2))
        self.t_prev = now
        ts = max(int(now * 1000), self.last_ts + 1)
        self.last_ts = ts
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(color, cv2.COLOR_BGR2RGB))
        pres, hres = self.pose.detect_for_video(img, ts), self.hands.detect_for_video(img, ts)
        out = {"state": self.state, "q": 0.0, "pose_img": None, "hand_img": None, "why": "no person"}

        meas = None
        if pres.pose_landmarks:
            pose_img = pres.pose_landmarks[0]
            out["pose_img"] = pose_img
            px = lambda i: (pose_img[i].x * cam.w, pose_img[i].y * cam.h)
            hi = self._pick_hand(hres, pose_img[at.R_WRIST], now) if hres.hand_landmarks else None
            hand_img = hres.hand_landmarks[hi] if hi is not None else None
            hw = np.array([[p.x, p.y, p.z] for p in hres.hand_world_landmarks[hi]]) if hi is not None else None
            out["hand_img"] = hand_img
            fit = self.handfit(depth, hand_img, hw, now) if hand_img is not None else None
            sw = self.torso.width_px(pose_img)
            keep = occluder_mask(fit["uv"], px(at.R_ELBOW), px(at.R_WRIST), sw) if fit else None
            out["torso_jump"] = self.torso.update(depth, pose_img, keep, now, px(at.R_WRIST)) if depth is not None else False
            out["why"] = "no right hand" if fit is None else None
            if fit is not None and self.torso.ready:
                S = self.torso.origin
                if fit["palm"][2] > S[2] + BEHIND_BODY:
                    fit["q"], out["why"] = 0.0, "hand behind body (background depth)"
                # 팔꿈치는 손에 가려진 픽셀만 뺌 (아래팔 선분은 팔꿈치에서 시작하므로 빼면 안 됨)
                keep_h = occluder_mask(fit["uv"], None, None, sw)
                E = cam.sample(depth, *px(at.R_ELBOW), win=4, q=30, keep=keep_h) if depth is not None else None
                if E is not None and fit["src"] == "depth" and fit["q"] > 0.5:
                    self.arm.add(S, E, fit["palm"])
                # 팔꿈치 깊이를 못 읽으면(화면 아래로 벗어남/가려짐) 화면 위치(Pose)는 그대로 쓰고 깊이만 직전 '손목 대비
                # 팔꿈치 깊이 차'로. 4번/5번이 팔꿈치 -> 손목 방향을 써서, 없으면 둘 다 멈췄음
                # (5번 측정이 끊긴 프레임의 87%, 한 번에 최대 2.1초). 팔 길이 측정에는 안 씀.
                if E is not None and fit["src"] == "depth":
                    self.E_rel, self.E_rel_t = E - fit["wrist"], now
                elif E is None and self.E_rel is not None and now - self.E_rel_t < ELBOW_HOLD_SEC:
                    E = cam.deproject(*px(at.R_ELBOW), float(fit["wrist"][2] + self.E_rel[2]))
                meas = dict(fit, E=E, hw=hw, S=S)
        if depth is None:
            out["why"] = "depth stale"

        # 5. 필터 (손 3D, 카메라 좌표)
        q = meas["q"] if meas else 0.0
        hp = self.kf(meas["palm"] if meas and q > 0 else None, q, now) if (meas or self.kf.x is not None) else None
        out.update(q=q, hand=hp)
        good = meas is not None and q > 0.2
        if good:
            self.last_good = now

        # 6. 상태: IDLE -> (손 1초 정지) -> ACTIVE <-> HOLD(놓침) -> 3초 -> IDLE
        if good and hp is not None:
            self.still.append((now, hp.copy()))
        while self.still and now - self.still[0][0] > STILL_SEC:
            self.still.popleft()
        lost = now - self.last_good
        if self.paused:
            self._set_state("PAUSED", now)
        elif self.state in ("IDLE", "PAUSED"):
            self._set_state("IDLE", now)
            pts = np.array([p for _, p in self.still]) if self.still else None
            if (good and self.torso.ready and pts is not None and len(pts) >= STILL_MIN_N and now - self.still[0][0] > 0.9 * STILL_SEC
                    and np.ptp(pts, axis=0).max() < STILL_SPAN):
                self._set_state("ACTIVE", now)
                self.tgt_prev = None
        elif self.state == "ACTIVE" and lost > HOLD_SEC:
            self._set_state("HOLD", now)
        elif self.state == "HOLD":
            if good:
                self._set_state("ACTIVE", now)
            elif lost > RELEASE_SEC:
                self._set_state("IDLE", now)
                if self.space_start:
                    self.paused = True
        out["state"] = self.state

        # 3. 매핑: (손 - 어깨) / 팔 길이 -> 로봇
        q_des = None
        if meas is not None and hp is not None and self.torso.ready:
            F = self.torso.frame()
            L = self.arm.value
            n = F @ (hp - self.torso.origin) / L                 # (앞, 왼쪽, 위), 팔 길이 단위
            target, self.az = hand_to_target(n, self.az)
            # 연결 순간 맞춘 관절 차이(off_q)는 연결 지점에서 손(로봇 목표점)이 떨어진 거리만큼 줄고 다시 늘지 않음.
            # 움직인 누적 거리로 줄이던 방식은 손을 멈추려 해도 생기는 흔들림이 쌓여 1~1.5초 만에 로봇이 27~34도
            # 저절로 올라왔음 (손은 1~2cm).
            raw_t = target.copy()
            k = None
            if self.off_q is not None:
                dist = float(np.linalg.norm(raw_t - self.raw0))
                k = min(self.clutch_k, float(np.exp(-max(0.0, dist - CLUTCH_DEAD_M) / CLUTCH_DECAY_M)))
            if self.tgt_prev is not None:                         # 로봇 손목 속도 제한
                step = target - self.tgt_prev
                lim = TARGET_SPEED * dt
                if np.linalg.norm(step) > lim:
                    target = self.tgt_prev + step / np.linalg.norm(step) * lim
            self.tgt_prev = target
            q_des, ik_err = self._ik(target)
            self.q_ik = dict(q_des)
            out.update(n=n, L=L, target=target, ik_err=ik_err)
            # 4번: 사람 손목 꺾임 = (손등 방향 수직각) - (아래팔 수직각), 로봇 그리퍼 각 = 로봇 아래팔 각 + 꺾임.
            # --wrist-abs면 로봇 그리퍼 각 = 손등 방향 수직각 (손가락만 굽히면 그리퍼는 그대로, 손 전체를 숙이면 따라감).
            # 손 자체 기준 꺾임(검지-새끼 뿌리 축)은 손을 옆으로 돌리면 그 축이 카메라 앞뒤를 향해 MediaPipe 깊이 오차가
            # 그대로 들어가 회전이 꺾임으로 샜음 (오른쪽으로 50~90도 돌리면 꺾지 않아도 +57도 ->
            # 그리퍼가 위로). 수직각은 화면 위아래 성분이 주가 되어 회전과 거의 무관 (상관 -0.09).
            P, E = meas["P"], meas["E"]
            if E is not None and q > 0.3:
                H3 = ee.hand_img3d(out["hand_img"], cam.w, cam.h)     # 화면 좌표 3D (카메라 축과 같은 방향)
                d_hand = F @ unit(H3[[5, 9, 13, 17]].mean(axis=0) - H3[0])
                d_fore = F @ (P[0] - E)
                if np.linalg.norm(d_fore) > 0.12:
                    flex = ee.pitch_of(d_hand) - ee.pitch_of(d_fore)
                    self.flex = float(self.f_flex(np.array([flex]), now)[0])
                    self.hand_pitch = float(self.f_hpitch(np.array([ee.pitch_of(d_hand)]), now)[0])
            el = self.kin.fk(q_des, "elbow_flex")[:3, 3]
            wr = self.kin.fk(q_des, ee.IK_POINT)[:3, 3]
            robot_fore = ee.pitch_of(wr - el)
            pitch_des = self.hand_pitch if self.wrist_abs else robot_fore + self.flex
            q_des = self.kin.solve_wrist(q_des, float(np.clip(pitch_des, -90, 90)), None, self.limits)
            # 5번: 팔뚝 회전각 (손바닥 아래 = 0)
            if E is not None and out["hand_img"] is not None:
                self.pron.fwd = F[0]
                pr = self.pron(E, P[0], meas["S"], rt.palm_normal_mp(out["hand_img"], cam.w, cam.h), self.torso.up)
                out["roll_h"] = pr
                if pr is not None:
                    raw = float(np.clip(rt.ROLL_DIR * pr + rt.ROLL_ZERO, -ROLL_CMD_MAX, ROLL_CMD_MAX))
                    rf = float(self.f_roll(np.array([raw]), now)[0])
                    if self.roll_out is None or abs(rf - self.roll_out) > ee.ROLL_BACKLASH:
                        self.roll_out = rf if self.roll_out is None else rf - np.sign(rf - self.roll_out) * ee.ROLL_BACKLASH
            q_des["wrist_roll"] = self.roll_out if self.roll_out is not None else self.goal["wrist_roll"]
            # 연결 순간: 로봇이 지금 자세(시작 자세)에서 그대로 시작하도록 관절마다 차이를 맞춤.
            # 연결 자세(손을 들고 멈춤)는 절대 매핑으로 로봇 중간 자세라서, 맞추지 않으면 연결하자마자 중간까지 튀어나감
            # (연결 직후 2초 동안 시작 자세에서 48~65도). 시작 자세(접힌 자세)는 IK 관절 범위
            # 밖이고 손목점이 조금만 움직여도 관절이 크게 바뀌는 곳이라 손목점이 아니라 관절에서 맞춤.
            if self.engage_pending:
                # 5번(손목 회전)은 빼서 그리퍼 방향 = 손바닥 방향을 항상 유지 (연결 순간 차이는 max_step 속도로 따라감)
                self.off_base = {j: self.goal[j] - q_des[j] for j in at.ARM_JOINTS if j != "wrist_roll"}
                self.off_q = dict(self.off_base)
                self.off_q0 = max(1e-6, max(abs(v) for v in self.off_q.values()))
                self.raw0, self.clutch_k = raw_t, 1.0
                self.engage_pending = False
            elif self.off_q is not None and k is not None:
                self.clutch_k = k
                self.off_q = {j: v * k for j, v in self.off_base.items()}
            if self.off_q is not None:
                if self.clutch_k < CLUTCH_END_K or max(abs(v) for v in self.off_q.values()) < 0.5:
                    self.off_q = None                             # 거의 다 줄었으면 절대 매핑 (남은 몇 도는 max_step 속도로)
                else:
                    for j, v in self.off_q.items():
                        q_des[j] += v
            # 4. 그리퍼
            m = hand_metrics(meas["hw"])
            g = self.grip(m["openness"], now, reliable=q > 0.5)
            gp = rt.open_gripper(g * 100.0, self.grip_state, dt)
            q_des["gripper"] = 100.0 - gp if ee.GRIPPER_INVERT else gp
            out.update(openness=m["openness"], grip=gp, flex=self.flex)

        # 로봇 명령: ACTIVE면 손을 따라감 (연결 직후에는 천천히), 일시정지/대기면 시작 자세로 천천히, HOLD면 그 자리
        # 보내기 직전 떨림 거르기: 관절별 One Euro(느리면 강하게, 빠르면 약하게) + 작은 데드밴드(모터가 미세하게
        # 왔다 갔다 하지 않게). 손이 거의 멈춘 동안 q_des가 5번 2.5~3.2도, 4번 1.1~2.1도, 그리퍼 1.1~2.2도,
        # 팔 0.4~0.9도(표준편차)씩 떨려 로봇 4/5번/그리퍼가 분당 9~15번 방향을 바꿨음.
        if self.state == "ACTIVE" and q_des is not None:
            ramp = float(np.clip((now - self.t_state) / RAMP_SEC, 0.15, 1.0))
            qf = self.f_cmd(np.array([q_des[j] for j in at.JOINTS]), now) if CMD_FILTER else [q_des[j] for j in at.JOINTS]
            for j, v in zip(at.JOINTS, qf):
                d = float(v) - self.goal[j]
                if abs(d) < CMD_DEADBAND[j]:
                    continue
                step = self.max_step * ramp * STEP_MULT.get(j, 1.0)
                self.goal[j] += float(np.clip(d, -step, step))
        elif self.state in ("IDLE", "PAUSED") and self.home_q is not None:
            for j in at.JOINTS:
                self.goal[j] += float(np.clip(self.home_q[j] - self.goal[j], -self.max_step, self.max_step))
        out["clutch"] = (max(abs(v) for v in self.off_q.values()) / self.off_q0) if self.off_q is not None else None
        out.update(goal=dict(self.goal), q_des=q_des, L=self.arm.value, s_hand=self.handfit.s_hand,
                   grip_lo=self.grip.lo, grip_hi=self.grip.hi, meas=meas)
        return out


LOG_COLS = ["state", "q", "src", "inliers", "hx", "hy", "hz", "shx", "shy", "shz", "nf", "nl", "nu", "L", "s_hand",
            "open", "grip_lo", "grip_hi", "flex", "torso_jump", "ms_cam", "ms_track", "ms_robot", "ms_loop",
            "roll_h"]
STATE_CODE = {"IDLE": 0, "ACTIVE": 1, "HOLD": 2, "PAUSED": 3}


def log_row(o):
    m, hp, S = o.get("meas"), o.get("hand"), None
    r = {"state": STATE_CODE[o["state"]], "q": o["q"], "L": o["L"], "grip_lo": o["grip_lo"], "grip_hi": o["grip_hi"],
         "torso_jump": float(bool(o.get("torso_jump")))}
    if m:
        r.update(src=1.0 if m["src"] == "depth" else 0.0, inliers=m["inliers"])
        S = m["S"]
    if hp is not None:
        r.update(hx=hp[0], hy=hp[1], hz=hp[2])
    if S is not None:
        r.update(shx=S[0], shy=S[1], shz=S[2])
    if "n" in o:
        r.update(nf=o["n"][0], nl=o["n"][1], nu=o["n"][2], open=o["openness"], flex=o["flex"])
    if o.get("s_hand") is not None:
        r["s_hand"] = o["s_hand"]
    if o.get("roll_h") is not None:
        r["roll_h"] = o["roll_h"]
    return r


# ---------------------------------------------------------------- 화면 (창 크기에 맞춰 매 프레임 배치)
WIN = "SO-101 body teleop"
STATE_COLOR = {"ACTIVE": (0, 200, 0), "HOLD": (0, 200, 255), "IDLE": (200, 200, 200), "PAUSED": (0, 0, 255)}
STATE_HINT = {"IDLE": "robot -> start pose | hold your right hand still for 1 s to start", "ACTIVE": "following",
              "HOLD": "hand lost - robot holding", "PAUSED": "robot -> start pose | press SPACE, then hold your right hand still for 1 s"}
FONT = cv2.FONT_HERSHEY_SIMPLEX


def screen_size():
    """주 모니터 해상도 (실제 픽셀). Windows가 아니면 1920x1080."""
    try:
        import ctypes
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)     # 배율(125% 등) 때문에 흐려지지 않게
        except Exception:
            ctypes.windll.user32.SetProcessDPIAware()
        u = ctypes.windll.user32
        return u.GetSystemMetrics(0), u.GetSystemMetrics(1)
    except Exception:
        return 1920, 1080


RENDER_MAX_W = 1920                # 이보다 넓은 창(4K 등)은 이 폭으로 그리고 창이 확대 (그리기 시간 유지)


def render_size(default):
    """창 크기와 같은 비율, 폭은 최대 RENDER_MAX_W."""
    w, h = default
    try:
        _, _, ww, wh = cv2.getWindowImageRect(WIN)
        if ww >= 320 and wh >= 240:
            w, h = ww, wh
    except cv2.error:
        pass
    k = min(1.0, RENDER_MAX_W / w)
    return int(w * k), int(h * k)


def put(img, text, org, s, color=(255, 255, 255), size=0.55, bold=1):
    cv2.putText(img, text, (int(org[0]), int(org[1])), FONT, size * s, color, max(1, round(bold * s)), cv2.LINE_AA)


def fit_text(text, width, s, size):
    """폭을 넘으면 뒤를 잘라 '...'를 붙임."""
    while len(text) > 4 and cv2.getTextSize(text, FONT, size * s, max(1, round(s)))[0][0] > width:
        text = text[:-4] + "..."
    return text


def draw_joint_plots(img, x0, y0, pw, ph_total, history, limits, s):
    """관절별 최근 PLOT_SECONDS초: 노랑=target, 하늘=actual. (x0, y0, pw, ph_total) 영역을 꽉 채움."""
    n, gap = len(at.JOINTS), int(8 * s)
    ph = max(20, (ph_total - gap * (n - 1)) // n)
    t_now = history[-1][0] if history else 0.0
    last = history[-1][1] if history else {"target": {}, "actual": {}}
    for r, j in enumerate(at.JOINTS):
        y = y0 + r * (ph + gap)
        cv2.rectangle(img, (x0, y), (x0 + pw, y + ph), (35, 35, 35), -1)
        lo, hi = (0.0, 100.0) if j == "gripper" else (-limits[j] - 5, limits[j] + 5)
        ymap = lambda v: int(y + ph - (np.clip(v, lo, hi) - lo) / (hi - lo) * ph)
        if lo < 0 < hi:
            cv2.line(img, (x0, ymap(0)), (x0 + pw, ymap(0)), (80, 80, 80), 1)
        for key, color in (("target", (0, 220, 255)), ("actual", (255, 200, 0))):
            pts = [(int(x0 + pw - (t_now - t) / at.PLOT_SECONDS * pw), ymap(d[key][j]))
                   for t, d in history if j in d[key] and t_now - t <= at.PLOT_SECONDS]
            if len(pts) > 1:
                cv2.polylines(img, [np.array(pts, np.int32)], False, color, max(1, round(2 * s)), cv2.LINE_AA)
        tv, av = last["target"].get(j, float("nan")), last["actual"].get(j, float("nan"))
        label = f"{j}   T {tv:6.1f}   A {av:6.1f}"
        (lw, lh), _ = cv2.getTextSize(label, FONT, 0.5 * s, max(1, round(s)))
        cv2.rectangle(img, (x0, y), (x0 + lw + int(12 * s), y + lh + int(12 * s)), (35, 35, 35), -1)
        put(img, label, (x0 + 6 * s, y + lh + 6 * s), s, size=0.5)


# ---- 미니맵: 사람 손 위치(어깨 기준, 팔 길이 단위 n = 앞, 왼쪽, 위)와 그 자리가 로봇에서 어떤 동작인지 (안내만)
# hand_to_target의 매핑: 로봇 회전각 = 손 방향각, 로봇 뻗는 거리 = ROBOT_SH[0] + ROBOT_REACH * 수평거리,
# 로봇 손목 높이 = ROBOT_SH[1] + ROBOT_REACH * (위 + UP_OFFSET). 그래서 로봇이 닿는 범위(clamp_cyl)는 사람 쪽에서
# '어깨보다 UP_OFFSET 아래 점을 중심으로 반지름 1(팔 길이)인 원' + '손목 높이 Z_MIN 아래 금지'.
MM_BG, MM_BAD, MM_GRID, MM_TXT = (30, 30, 30), (30, 30, 70), (70, 70, 70), (150, 150, 150)
MM_NU_FLOOR = (rt.Z_MIN - ROBOT_SH[1]) / ROBOT_REACH - UP_OFFSET      # 이보다 낮은 손 = 로봇 손목 높이 하한


def robot_to_n(xyz):
    """로봇 손목점 (base 좌표 m) -> 같은 자리로 매핑되는 사람 손 n (hand_to_target의 역)."""
    rad, az = float(np.hypot(xyz[0], xyz[1])), float(np.arctan2(xyz[1], xyz[0]))
    hr = (rad - ROBOT_SH[0]) / ROBOT_REACH
    return np.array([hr * np.cos(az), hr * np.sin(az), (xyz[2] - ROBOT_SH[1]) / ROBOT_REACH - UP_OFFSET])


def n_reachable(n):
    hr = float(np.hypot(n[0], n[1]))
    return hr * hr + (n[2] + UP_OFFSET) ** 2 <= 1.0 and n[2] >= MM_NU_FLOOR


def draw_minimap(img, x0, y0, w, h, mm, s):
    """왼쪽: 위에서 본 그림 (좌우/앞뒤 -> 로봇 회전/뻗기), 오른쪽: 옆에서 본 그림 (거리/높이 -> 로봇 뻗기/높이).
    각 그림은 자기 칸(ROI) 안에만 그림 (밖으로 넘치는 원은 잘림)."""
    gap = int(10 * s)
    vw = (w - gap) // 2
    th = max(1, round(s))
    col = {"ACTIVE": (0, 200, 0), "HOLD": (0, 200, 255)}.get(mm["state"], (160, 160, 160))
    hand, robot, trail = mm.get("hand"), mm.get("robot"), mm.get("trail", [])
    top = int(24 * s)                                                         # 제목 줄

    def dots(roi, P):
        r = int(9 * s)
        inside = lambda n: tuple(int(np.clip(v, r, lim - r)) for v, lim in zip(P(n), (roi.shape[1], roi.shape[0])))
        for a, b in zip(trail, trail[1:]):
            cv2.line(roi, P(a), P(b), (90, 90, 90), th, cv2.LINE_AA)
        if robot is not None:
            cv2.circle(roi, inside(robot), r, (255, 200, 0), max(2, th), cv2.LINE_AA)
        if hand is not None:                                                  # 그림 밖이면 가장자리에
            cv2.circle(roi, inside(hand), int(6 * s), col, -1, cv2.LINE_AA)

    # 위에서 본 그림: 화면 위 = 앞, 화면 왼쪽 = 사람 왼쪽 (사람 뒤에서 내려다본 방향)
    roi = img[y0:y0 + h, x0:x0 + vw]
    roi[:] = MM_BAD
    k = min(vw / 2.25, (h - top) / 1.25)
    ox, oy = vw // 2, int(h - 0.12 * k)
    P1 = lambda n: (int(ox - n[1] * k), int(oy - n[0] * k))
    cv2.circle(roi, (ox, oy), int(k), MM_BG, -1, cv2.LINE_AA)                # 가장 좋은 높이에서 닿는 범위
    cv2.rectangle(roi, (0, oy + 1), (vw, h), MM_BAD, -1)                      # 몸 뒤쪽
    for hr in (0.25, 0.5, 0.75):
        cv2.circle(roi, (ox, oy), int(hr * k), MM_GRID, 1, cv2.LINE_AA)
    for deg in (-60, -30, 0, 30, 60):
        a = np.radians(deg)
        end = P1((np.cos(a), np.sin(a), 0))
        cv2.line(roi, (ox, oy), end, MM_GRID, 1, cv2.LINE_AA)
        lab = "0" if deg == 0 else f"{'L' if deg > 0 else 'R'}{abs(deg)}"
        put(roi, lab, (end[0] - 10 * s, max(top + 10 * s, end[1] - 4 * s)), s, MM_TXT, size=0.4)
    for hr in (0.25, 0.5, 0.75):                                             # 로봇이 뻗는 거리 (받침대에서)
        put(roi, f"{(ROBOT_SH[0] + ROBOT_REACH * hr) * 100:.0f}cm", (ox + 4 * s, oy - hr * k + 12 * s), s, MM_TXT, size=0.34)
    if hand is not None:                                                      # 지금 손 높이에서 닿는 범위
        r_now = np.sqrt(max(0.0, 1.0 - (hand[2] + UP_OFFSET) ** 2))
        cv2.ellipse(roi, (ox, oy), (int(r_now * k), int(r_now * k)), 0, 180, 360, (0, 140, 255), th, cv2.LINE_AA)
    cv2.circle(roi, (ox, oy), int(4 * s), (255, 255, 255), -1)
    dots(roi, P1)
    cv2.rectangle(roi, (0, 0), (vw, top), (45, 45, 45), -1)
    put(roi, "TOP  turn / reach", (6 * s, 17 * s), s, MM_TXT, size=0.45)

    # 옆에서 본 그림: 가로 = 수평 거리, 세로 = 높이
    xb = x0 + vw + gap
    roi = img[y0:y0 + h, xb:xb + vw]
    roi[:] = MM_BAD
    k2 = min(vw / 1.35, (h - top) / 1.7)
    ox2, oy2 = int(0.12 * k2), int(top + 0.72 * k2)
    P2 = lambda n: (int(ox2 + np.hypot(n[0], n[1]) * k2), int(oy2 - n[2] * k2))
    cv2.circle(roi, (ox2, int(oy2 + UP_OFFSET * k2)), int(k2), MM_BG, -1, cv2.LINE_AA)
    cv2.rectangle(roi, (0, int(oy2 - MM_NU_FLOOR * k2)), (vw, h), MM_BAD, -1)
    cv2.rectangle(roi, (0, 0), (ox2 - 1, h), MM_BAD, -1)
    for hr in (0.25, 0.5, 0.75):
        cv2.line(roi, (int(ox2 + hr * k2), top), (int(ox2 + hr * k2), h), MM_GRID, 1, cv2.LINE_AA)
    for zc in (10, 20, 30):                                                   # 로봇 손목 높이 (받침대 바닥에서)
        yy = int(oy2 - ((zc / 100 - ROBOT_SH[1]) / ROBOT_REACH - UP_OFFSET) * k2)
        if top < yy < h:
            cv2.line(roi, (ox2, yy), (vw, yy), MM_GRID, 1, cv2.LINE_AA)
            put(roi, f"h {zc}cm", (vw - 58 * s, yy - 4 * s), s, MM_TXT, size=0.34)
    yf = int(oy2 - MM_NU_FLOOR * k2)
    if yf + 14 * s < h:
        put(roi, f"robot min h {rt.Z_MIN * 100:.0f}cm", (vw - 120 * s, yf + 14 * s), s, MM_TXT, size=0.34)
    cv2.circle(roi, (ox2, oy2), int(4 * s), (255, 255, 255), -1)
    put(roi, "shoulder", (ox2 + 6 * s, oy2 - 6 * s), s, MM_TXT, size=0.34)
    dots(roi, P2)
    cv2.rectangle(roi, (0, 0), (vw, top), (45, 45, 45), -1)
    put(roi, "SIDE  reach / height", (6 * s, 17 * s), s, MM_TXT, size=0.45)


def minimap_status(mm):
    """미니맵 아래 한 줄: 범위 밖 / 시작 자세 맞추는 중 / IK 오차."""
    hand = mm.get("hand")
    if hand is None:
        return "hand not measured", (160, 160, 160)
    if not n_reachable(hand):
        return "OUT OF REACH - robot waits at the edge", (0, 80, 255)
    if mm.get("clutch") is not None:
        return f"aligning from start pose: {mm['clutch'] * 100:.0f}% left (move to finish)", (0, 200, 255)
    if mm.get("ik_err", 0.0) > 0.01:
        return f"robot can't match hand: {mm['ik_err'] * 100:.1f} cm off", (0, 80, 255)
    return "dot = your hand,  cyan ring = robot,  red = robot can't go", (170, 170, 170)


class RobotCam:
    """SO-101 손목 카메라(USB, 예: Innomaker U20CAM)를 별도 스레드에서 읽어 최신 프레임만 보관. 화면 표시용이라
    제어 루프와 무관 (못 열거나 끊겨도 텔레옵은 그대로).

    RealSense가 USB 2.1이면 대역폭이 빠듯해서, 손목 카메라가 비압축(YUY2)으로 열리면 RealSense 깊이가
    거의 끊김 (5초에 150 -> 3프레임, 텔레옵이 멈춤). DirectShow는 해상도를 먼저 정한 뒤 MJPG를 요청해야 MJPG로
    열림 (반대 순서면 YUY2). MJPG면 1280x720에서도 깊이 122/122. MJPG가 안 되면 320x240으로 낮춤 (YUY2 320x240은
    깊이 121/121). 화면에 안 보이는 동안(DEPTH 탭)은 카메라를 닫아 대역폭을 아예 쓰지 않음."""

    def __init__(self, index, width=640, height=480):
        self.index, self.size = index, (width, height)
        self.cap, self.ok, self.fmt = None, False, ""
        self.frame, self.n, self.fps = None, 0, 0.0
        self.want = True                          # False면 닫음 (DEPTH 탭)
        self._stop = threading.Event()
        self.th = threading.Thread(target=self._loop, name="robot_cam", daemon=True)
        self.th.start()

    def _open(self):
        w, h = self.size
        cap = cv2.VideoCapture(self.index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            print(f"[robot cam] index {self.index}: 열 수 없음")
            return None
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))   # 해상도 다음에 (순서 중요)
        v = int(cap.get(cv2.CAP_PROP_FOURCC))
        fmt = "".join(chr((v >> 8 * i) & 255) for i in range(4))
        if fmt != "MJPG" and w * h > 320 * 240:
            print(f"[robot cam] MJPG로 열리지 않음({fmt}) -> RealSense 깊이를 지키려고 320x240으로 낮춤")
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)
        self.fmt = f"{fmt} {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}"
        print(f"[robot cam] index {self.index}: 열림 ({self.fmt})")
        return cap

    def _loop(self):
        t0, n0 = time.perf_counter(), 0
        while not self._stop.is_set():
            if not self.want:
                if self.cap is not None:
                    self.cap.release()
                    self.cap, self.ok, self.frame = None, False, None
                time.sleep(0.05)
                continue
            if self.cap is None:
                self.cap = self._open()
                self.ok = self.cap is not None
                if self.cap is None:
                    time.sleep(2.0)                   # 못 열면 2초 뒤 다시
                    continue
            ok, fr = self.cap.read()
            if not ok:
                time.sleep(0.05)
                continue
            self.frame, self.n = fr, self.n + 1
            if time.perf_counter() - t0 > 1.0:
                self.fps, t0, n0 = (self.n - n0) / (time.perf_counter() - t0), time.perf_counter(), self.n
        if self.cap is not None:
            self.cap.release()

    def set_visible(self, visible):
        self.want = visible

    def stop(self):
        self._stop.set()
        self.th.join(timeout=2.0)


CAM_TABS = [("DEPTH", "1  DEPTH CAM"), ("ROBOT", "2  ROBOT CAM"), ("BOTH", "3  BOTH")]


def fit_image(canvas, img, x, y, w, h, label, s):
    """img를 (x, y, w, h) 안에 비율 유지해 가운데 배치 + 왼쪽 위 이름표. img가 None이면 안내 문구."""
    if img is None:
        put(canvas, "robot camera: no image (check --robot-cam index)", (x + 12 * s, y + h / 2), s, (0, 120, 255), size=0.6)
        return
    ih, iw = img.shape[:2]
    k = min(w / iw, h / ih)
    cw, ch = max(1, int(iw * k)), max(1, int(ih * k))
    cx, cy = x + (w - cw) // 2, y + (h - ch) // 2
    canvas[cy:cy + ch, cx:cx + cw] = cv2.resize(img, (cw, ch), interpolation=cv2.INTER_LINEAR)
    (lw, lh), _ = cv2.getTextSize(label, FONT, 0.55 * s, max(1, round(s)))
    cv2.rectangle(canvas, (cx, cy), (cx + lw + int(14 * s), cy + lh + int(14 * s)), (0, 0, 0), -1)
    put(canvas, label, (cx + 7 * s, cy + lh + 7 * s), s, (255, 255, 255), size=0.55)


def draw_cam_area(canvas, view, cams, box_w, box_h, landscape, H, ui):
    """카메라 영역 위에 탭(DEPTH / ROBOT / BOTH) + 고른 카메라. ui["tabs"]에 클릭 판정용 사각형을 넣음."""
    st = float(np.clip(H / 900, 0.6, 2.5))
    bar = int(40 * st)
    tab_w = min(box_w // 3, int(240 * st))
    ui["tabs"] = []
    cv2.rectangle(canvas, (0, 0), (box_w, bar), (24, 24, 24), -1)
    for k, (key, label) in enumerate(CAM_TABS):
        x0, x1 = k * tab_w, (k + 1) * tab_w - 2
        on = cams["tab"] == key
        cv2.rectangle(canvas, (x0, 0), (x1, bar), (70, 70, 70) if on else (38, 38, 38), -1)
        if on:
            cv2.rectangle(canvas, (x0, bar - int(4 * st)), (x1, bar), (0, 200, 255), -1)
        put(canvas, label, (x0 + 12 * st, bar * 0.68), st, (255, 255, 255) if on else (150, 150, 150), size=0.55)
        ui["tabs"].append((key, x0, 0, x1, bar))
    rc = cams.get("robot")
    rlab = f"ROBOT CAM  {cams.get('robot_fps', 0.0):.0f}fps  {cams.get('robot_fmt', '')}"
    ay, ah = bar, box_h - bar
    if cams["tab"] == "DEPTH":
        fit_image(canvas, view, 0, ay, box_w, ah, "DEPTH CAM (RealSense)", st)
    elif cams["tab"] == "ROBOT":
        fit_image(canvas, rc, 0, ay, box_w, ah, rlab, st)
    elif landscape:                                              # BOTH: 가로 화면이면 위아래
        fit_image(canvas, view, 0, ay, box_w, ah // 2, "DEPTH CAM (RealSense)", st)
        fit_image(canvas, rc, 0, ay + ah // 2, box_w, ah - ah // 2, rlab, st)
    else:                                                        # 세로 화면이면 좌우
        fit_image(canvas, view, 0, ay, box_w // 2, ah, "DEPTH CAM (RealSense)", st)
        fit_image(canvas, rc, box_w // 2, ay, box_w - box_w // 2, ah, rlab, st)


def compose(view, o, info, history, limits, size, mm=None, cams=None, ui=None):
    """카메라 영상(좌우 반전된 화면) + 상태/측정값/미니맵/관절 그래프를 size=(W, H) 화면 하나로.
    cams가 있으면({"tab", "robot", "robot_fps"}) 카메라 영역 위에 탭을 두고 뎁스/로봇/둘 다 중 고른 것을 보여 줌."""
    W, H = size
    canvas = np.full((H, W, 3), 18, np.uint8)
    vh, vw = view.shape[:2]
    landscape = W >= H * 1.1
    # 카메라: 가로 화면이면 왼쪽(최대 폭 68%), 세로 화면이면 위(최대 높이 60%)
    box_w, box_h = (int(W * 0.68), H) if landscape else (W, int(H * 0.6))
    if cams is None:
        k = min(box_w / vw, box_h / vh)
        cw, ch = int(vw * k), int(vh * k)
        cx, cy = ((box_w - cw) // 2, (H - ch) // 2) if landscape else ((W - cw) // 2, 0)
        canvas[cy:cy + ch, cx:cx + cw] = cv2.resize(view, (cw, ch), interpolation=cv2.INTER_LINEAR)
        px, py = (cx + cw, 0) if landscape else (0, ch)               # 패널 영역
    else:                                                             # 탭: 카메라 영역 크기 고정 (탭을 바꿔도 패널이 안 움직임)
        draw_cam_area(canvas, view, cams, box_w, box_h, landscape, H, ui if ui is not None else {})
        px, py = (box_w, 0) if landscape else (0, box_h)
    pw, ph = W - px, H - py
    s = float(np.clip(min(pw / 520, H / 900) if landscape else min(W / 900, ph / 520), 0.6, 2.5))
    m, line = int(16 * s), int(28 * s)
    x, y, tw = px + m, py + m, pw - 2 * m
    # 상태 (크게)
    st = o["state"]
    cv2.rectangle(canvas, (px, py), (W, py + int(58 * s)), (40, 40, 40), -1)
    cv2.rectangle(canvas, (px, py), (px + int(10 * s), py + int(58 * s)), STATE_COLOR[st], -1)
    put(canvas, st, (x + 6 * s, y + 26 * s), s, STATE_COLOR[st], size=1.0, bold=2)
    y += int(58 * s)
    put(canvas, fit_text(STATE_HINT[st], tw, s, 0.55), (x, y + 6 * s), s, STATE_COLOR[st])
    y += line
    # 측정값
    for txt in info:
        put(canvas, fit_text(txt, tw, s, 0.5), (x, y + 6 * s), s, size=0.5)
        y += int(24 * s)
    y += int(6 * s)
    # 미니맵 (손 위치 -> 로봇 동작 구간)
    if mm is not None:
        mm_h = int(min(tw * 0.62, (H - y) * 0.42))
        draw_minimap(canvas, x, y, tw, mm_h, mm, s)
        y += mm_h + int(6 * s)
        txt, c = minimap_status(mm)
        put(canvas, fit_text(txt, tw, s, 0.48), (x, y + 12 * s), s, c, size=0.48)
        y += int(24 * s)
    # 관절 그래프 (남은 높이 전부)
    legend_h = int(26 * s)
    draw_joint_plots(canvas, x, y, tw, H - y - m - legend_h, history, limits, s)
    put(canvas, "yellow = target   cyan = actual   |   F11 fullscreen", (x, H - m), s, (170, 170, 170), size=0.45)
    return canvas


def park(robot, q_rest, max_step, timeout=6.0):
    """종료 전 시작 자세로 천천히 돌아감 (바로 힘을 끄면 뻗은 팔이 떨어짐)."""
    try:
        obs = robot.get_observation()
        goal = {j: float(obs[f"{j}.pos"]) for j in at.JOINTS}
        t0 = time.monotonic()
        print("[exit] 시작 자세로 돌아가는 중...")
        while time.monotonic() - t0 < timeout:
            for j in at.JOINTS:
                goal[j] += float(np.clip(q_rest[j] - goal[j], -max_step, max_step))
            robot.send_action({f"{j}.pos": v for j, v in goal.items()})
            obs = robot.get_observation()
            if max(abs(q_rest[j] - float(obs[f"{j}.pos"])) for j in at.ARM_JOINTS) < 4.0:
                break
            time.sleep(0.03)
    except Exception as e:
        print("[exit] 돌아가기 실패:", e)


def main():
    from rs_cam import RSCamera
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", action="store_true")
    ap.add_argument("--port", default="COM3")
    ap.add_argument("--id", default=at.default_robot_id(), help="로봇 캘리브레이션 이름 (생략 시 자동)")
    ap.add_argument("--max-step", type=float, default=3.0, help="프레임당 관절 최대 이동(도)")
    ap.add_argument("--no-log", action="store_true")
    ap.add_argument("--robot-cam", type=int, default=None,
                    help="SO-101 손목 카메라 번호 (OpenCV/DirectShow). 주면 화면 위 탭으로 뎁스/로봇/둘 다 전환 (클릭 또는 1/2/3)")
    ap.add_argument("--robot-cam-size", default="640x480", help="손목 카메라 해상도 (예: 1280x720)")
    ap.add_argument("--wrist-rel", action="store_true",
                    help="4번: 팔뚝 대비 손목 꺾임만큼 (기본은 손가락이 가리키는 수직 방향 = 그리퍼 수직 방향)")
    ap.add_argument("--wrist-abs", action="store_true", help="(기본값, 예전 명령 호환용)")
    ap.add_argument("--space-start", action="store_true",
                    help="SPACE를 눌러야 연결 대기 (시작할 때, 손을 놓쳐 해제된 뒤)")
    args = ap.parse_args()

    kin = SO101Kinematics()
    lim = at.load_robot_limits(args.id)
    limits = {j: (-lim[j], lim[j]) for j in at.ARM_JOINTS}
    cam_rs = RSCamera()
    cam = Depth3D.from_rs(cam_rs.intr)
    up = cam_rs.up if cam_rs.up is not None else np.array([0.0, -1.0, 0.0])
    robot = None
    if args.robot:
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
        robot = SO101Follower(SO101FollowerConfig(port=args.port, id=args.id))
        try:
            at.connect_robot(robot)
        except Exception:
            cam_rs.stop()
            raise

    def read_robot():
        if robot:
            obs = robot.get_observation()
            return {j: float(obs[f"{j}.pos"]) for j in at.JOINTS}
        return None

    actual = read_robot() or dict(ee.SIM_START)
    start_q = dict(actual)                 # 종료할 때 이 자세로 돌아간 뒤 힘을 끔
    bt = BodyTeleop(cam, up, kin, limits, actual, max_step=args.max_step, space_start=args.space_start,
                    home_q=start_q, wrist_abs=not args.wrist_rel)
    log = None if args.no_log else at.CsvLog(at.HERE / "logs" / time.strftime("body_%Y%m%d_%H%M%S.csv"), LOG_COLS)
    print(__doc__)

    # 제어 스레드: 카메라 -> 측정 -> 로봇 -> 로그 (화면과 무관하게 카메라 속도로).
    # 메인 스레드: 최신 상태를 받아 화면 그리기 + 키 입력 (OpenCV 창은 메인 스레드에서).
    stop = threading.Event()
    shared = {"snap": None, "seq": 0, "error": None}
    lock = threading.Lock()

    def control():
        nonlocal actual
        history, trail, t0 = [], collections.deque(), time.perf_counter()
        loop_t, fps, fps_n, fps_t = time.perf_counter(), 0.0, 0, time.perf_counter()
        ms = {"cam": 0.0, "track": 0.0, "robot": 0.0, "loop": 0.0}
        try:
            while not stop.is_set():
                t_a = time.perf_counter()
                ok, color, depth = cam_rs.read()
                if not ok:
                    continue
                t_b = time.perf_counter()
                now = t_b - t0
                o = bt.step(color, depth, now, actual)
                t_c = time.perf_counter()
                if robot and o["state"] != "HOLD":                 # HOLD: 마지막 명령 자리에서 멈춤
                    robot.send_action({f"{j}.pos": v for j, v in o["goal"].items()})
                try:
                    actual = read_robot() or dict(o["goal"])
                except Exception as e:
                    print("[robot] 위치 읽기 실패:", e)
                t_d = time.perf_counter()
                cmd = o["q_des"] or {}
                ms = {"cam": (t_b - t_a) * 1e3, "track": (t_c - t_b) * 1e3, "robot": (t_d - t_c) * 1e3,
                      "loop": (t_d - loop_t) * 1e3}
                loop_t = t_d
                if log:
                    row = log_row(o)
                    row.update({f"ms_{k}": v for k, v in ms.items()})
                    log.write(now, o["state"] == "ACTIVE", o["q"] > 0.2, {}, cmd, o["goal"], actual, row)
                fps_n += 1
                if t_d - fps_t > 1:
                    fps, fps_n, fps_t = fps_n / (t_d - fps_t), 0, t_d
                history.append((now, {"target": dict(cmd), "actual": dict(actual)}))
                while history and now - history[0][0] > at.PLOT_SECONDS:
                    history.pop(0)
                at.draw(color, o["pose_img"], o["hand_img"])
                if o.get("n") is not None and o["q"] > 0.2:
                    trail.append((now, np.array(o["n"])))
                while trail and now - trail[0][0] > 2.0:
                    trail.popleft()
                mm = {"state": o["state"], "hand": np.array(o["n"]) if o.get("n") is not None and o["q"] > 0.2 else None,
                      "robot": robot_to_n(kin.fk(actual, ee.IK_POINT)[:3, 3]), "trail": [p for _, p in trail],
                      "clutch": o.get("clutch"), "ik_err": o.get("ik_err", 0.0)}
                m = o.get("meas")
                sh_d = f"{bt.torso.origin[2]:.2f}m" if bt.torso.ready else "-"
                snap = {"view": cv2.flip(color, 1), "o": {"state": o["state"]}, "history": list(history), "ms": ms, "mm": mm,
                        "info": [f"quality {o['q']:.2f}  ({m['src'] if m else '-'}, {m['inliers'] if m else 0}/{m['visible'] if m else 0} depth pts on hand)",
                                 f"note: {o['why']}" if o.get("why") else "note: -",
                                 f"arm length {o['L'] * 100:.0f} cm  ({len(bt.arm.hist)} samples)",
                                 f"hand {m['z']:.2f} m from camera" if m else "hand -",
                                 f"shoulder dist {sh_d}",
                                 f"grip  fist {o['grip_lo']:.2f}  open {o['grip_hi']:.2f}",
                                 f"wrist: bend {o.get('flex', 0.0):+.0f}, fingers {bt.hand_pitch:+.0f} deg from level ({'ABS: fingers -> gripper' if bt.wrist_abs else 'REL: bend -> gripper'}) -> robot {o['goal']['wrist_flex']:+.0f}",
                                 (f"wrist turn: hand {o['roll_h']:+.0f} -> robot {o['goal']['wrist_roll']:+.0f} deg  (sideways grip ~ 90)"
                                  if o.get("roll_h") is not None else
                                  f"wrist turn: hand - (not measured) -> robot {o['goal']['wrist_roll']:+.0f} deg"),
                                 f"{fps:.0f} fps{'' if robot else '  |  SIM (no robot)'}  |  SPACE pause, q quit"]}
                with lock:
                    shared["snap"], shared["seq"] = snap, shared["seq"] + 1
        except Exception as e:
            shared["error"] = e
            stop.set()

    screen = screen_size()
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL | cv2.WINDOW_FREERATIO)
    cv2.setWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    fullscreen, seen, draw_ms, last_space = True, 0, 0.0, -1e9
    # 손목 카메라 탭 (--robot-cam): 화면 표시 전용, 제어 루프와 무관
    rcam, ui, tab = None, {"tabs": [], "click": None}, "BOTH"
    if args.robot_cam is not None:
        rw, rh = (int(v) for v in args.robot_cam_size.lower().split("x"))
        rcam = RobotCam(args.robot_cam, rw, rh)

        def on_mouse(event, mx, my, flags, param):           # 창이 늘어나 있어도 OpenCV가 이미지 좌표로 바꿔 줌
            if event == cv2.EVENT_LBUTTONDOWN:
                ui["click"] = (mx, my)
        cv2.setMouseCallback(WIN, on_mouse)
    worker = threading.Thread(target=control, name="control", daemon=True)
    worker.start()
    try:
        while not stop.is_set():
            with lock:
                snap, seq = shared["snap"], shared["seq"]
            if snap is not None and seq != seen:          # 새 프레임이 왔을 때만 다시 그림
                seen = seq
                t_a = time.perf_counter()
                ms = snap["ms"]
                info = snap["info"] + [f"time ms: loop {ms['loop']:.0f} = camera wait {ms['cam']:.0f} + tracking "
                                       f"{ms['track']:.0f} + robot {ms['robot']:.0f} | draw {draw_ms:.0f}"]
                if rcam is not None:
                    rcam.set_visible(tab != "DEPTH")          # DEPTH 탭이면 손목 카메라를 닫아 USB 대역폭을 비움
                cams = None if rcam is None else {"tab": tab, "robot": rcam.frame, "robot_fps": rcam.fps,
                                                  "robot_fmt": rcam.fmt}
                cv2.imshow(WIN, compose(snap["view"], snap["o"], info, snap["history"], lim, render_size(screen), snap["mm"],
                                        cams, ui))
                draw_ms = 0.8 * draw_ms + 0.2 * (time.perf_counter() - t_a) * 1e3
            key = cv2.waitKeyEx(10)
            if key == 0x7A0000:                                  # F11: 전체 화면 <-> 창
                fullscreen = not fullscreen
                cv2.setWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN,
                                      cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL)
                if not fullscreen:
                    cv2.resizeWindow(WIN, screen[0] * 2 // 3, screen[1] * 2 // 3)
            key &= 0xFF
            if key in (ord("q"), 27):
                break
            if rcam is not None:                                      # 탭: 1/2/3 키 또는 클릭
                if key in (ord("1"), ord("2"), ord("3")):
                    tab, seen = CAM_TABS[key - ord("1")][0], -1
                if ui["click"] is not None:
                    cx_, cy_ = ui["click"]
                    ui["click"] = None
                    for name, x0, y0, x1, y1 in ui["tabs"]:
                        if x0 <= cx_ <= x1 and y0 <= cy_ <= y1:
                            tab, seen = name, -1
            if key == ord(" "):
                # 누르고 있으면 키 자동 반복으로 SPACE가 계속 들어옴 -> 처음 한 번만 (7초에 37번 토글)
                t_key = time.monotonic()
                if t_key - last_space > SPACE_HOLD_SEC:
                    bt.paused = not bt.paused
                    print("[pause]", "일시정지" if bt.paused else "재개 (손을 1초 멈추면 다시 연결)")
                last_space = t_key
    finally:
        stop.set()
        worker.join(timeout=5)
        if rcam is not None:
            rcam.stop()
        cam_rs.stop()
        cv2.destroyAllWindows()
        if log:
            log.close()
        if robot:
            park(robot, start_q, args.max_step)
            robot.disconnect()
    if shared["error"] is not None:
        raise shared["error"]


if __name__ == "__main__":
    main()
