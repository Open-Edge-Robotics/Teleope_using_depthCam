"""웹캠(Osmo) 손 추적 -> SO-101 손목 점 위치 IK + 그리퍼 방향 텔레옵.

레퍼런스(robo_mimic, mediapipe-so101, LeRobot phone teleop)와 같은 구조:
  - 클러치: SPACE로 연결하면 그 순간 손 위치 = 로봇 홈 자세. 이후 손이 움직인 만큼 로봇 손목 점이 움직임
    (손이 잠깐 사라졌다 돌아오면 그 자리에서 이어서)
  - 위치: 화면 좌우/상하 이동(손 크기로 m 환산) + Pose 어깨->손목 앞뒤 거리
    -> IK 전에 목표 위치를 One Euro로 거르고 프레임당 이동량 제한 (robo_mimic TargetSmoother, mediapipe-so101)
  - 1~3번 관절: 손목 점 위치 IK (so101_kin.py, URDF). 손목을 꺾어도 팔은 그대로
  - 4번: 손끝 방향(월드 기준 위아래 각) = 그리퍼 위아래 각. p 키로 현재 각도에 고정 가능
  - 5번: 손 돌림 절대각 (악수 자세 = 집게 좌우로 닫힘)
  - 그리퍼: 다섯 손가락 임계값(gripper_calib.json) + 비대칭 필터 + 래칫 (mediapipe-so101)

실행:
  python ee_teleop.py            # 미리보기: 가상 로봇으로 IK 결과만 표시
  python ee_teleop.py --robot    # 실제 로봇
키: SPACE 연결/해제, 1/2/3 자세 캡처, m 팔 모양/손 위치 모드, w/s 로봇 앞/뒤 1cm(손 위치 모드), p 그리퍼 위아래 각 고정, r 손목 돌림 고정, q 종료
"""
import argparse
import time

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

import arm_teleop as at
from scipy.spatial.transform import Rotation

from so101_kin import SO101Kinematics

# ---- 조정값 ----
CAM_F_PX = 550.0         # 카메라 초점거리(px, 1280x720 기준). Osmo 광각 추정값 - 앞뒤 이동량 환산에만 쓰임
HAND_PX_TARGET = 0.055   # 손바닥(손목->중지 뿌리) 화면 길이 목표: 화면 폭의 5.5% 이상 (1080p 약 105px).
SHOULDER_M = 0.38        # 사람 어깨 폭(m): 화면 이동량(px) -> m 환산 기준 (Pose 어깨 폭은 세션 내내 149~189px로 안정)
# 손으로 앞뒤(깊이) 조종: 기본 끔. 카메라 한 대(정면 아래, 광각)로는 손 크기/Pose 깊이 모두 신뢰 불가
#  (시연 녹화 재분석: 손 축척이 1.2초 중앙값 필터 후에도 19배 변동, Pose 깊이는 팔을 뻗을수록 오히려 감소,
#   카메라가 올려다봐서 손을 위로 들면 멀어지는 것도 앞뒤로 섞임). 대신 w/s 키로 앞뒤 이동.
DEPTH_FROM_HAND = False
DEPTH_KEY_STEP = 0.01    # w/s 한 번에 로봇 손목 앞뒤 이동(m)
# 축별 배율: 사람 손 이동 -> 로봇 손목 이동 (0.5 = 사람 20cm -> 로봇 10cm). 시연을 녹화해 보고 축마다 따로 맞춤
# 손이 몸보다 카메라에 가까워 어깨 폭 기준 환산은 손 이동을 크게 잡음(약 2.2mm/px) -> 화면에서 손 ±300px 이동이
# 로봇 손목 약 ±15cm가 되도록 0.22 (이전 손 축척 기준 0.5와 비슷한 실제 배율, 대신 연결 순간 값에 흔들리지 않음)
SCALE = {"right": 0.22, "up": 0.22, "toward_cam": 0.5}   # right는 아래 PAN_DEG_PER_M로 대체됨(원통 매핑)
PAN_DEG_PER_M = 110.0    # 사람 손 좌우 1cm -> 1번 약 1.1도 (손 왼쪽 56cm -> 약 -62도)
DEPTH_DEADBAND = 0.015   # 앞뒤는 1.5cm 미만 변화 무시 (손 축척 떨림 약 1cm)
TWIST_FLIP_FRAMES = 15   # 손바닥 뒤집힘(180도 근처 점프)은 15프레임까지 무시
# 사람 기준 이동(오른쪽, 위, 카메라 쪽) -> 로봇 base 좌표(x 앞, y 왼쪽, z 위). 방향이 반대면 부호를 바꾸세요
AXIS = {"right": ("y", -1), "up": ("z", +1), "toward_cam": ("x", +1)}
PITCH_GAIN = 1.0         # 손이 위아래로 향한 각(수평=0) -> 그리퍼 위아래 각
PITCH_OFFSET = 0.0       # 손이 수평일 때 그리퍼 각(도). 음수면 그리퍼가 그만큼 아래를 봄
PITCH_JUMP = 25.0        # 손끝 각이 한 프레임에 이보다 크게 바뀌면 오검출로 무시 (5프레임 지속되면 인정)
PITCH_RATE = 60.0        # 그리퍼 위아래 각 목표의 최대 변화 속도(도/초)
GRIPPER_INVERT = False   # 손을 벌리면 그리퍼 열림 (실제 로봇에서 확인)
# SPACE로 연결할 때 로봇 기준 자세: 손목 점 앞 18.6cm, 높이 19.1cm (작업공간 가운데, 정면)
HOME_Q = {"shoulder_pan": 0.0, "shoulder_lift": -20.0, "elbow_flex": 40.0, "wrist_flex": 0.0, "wrist_roll": 0.0}
ROLL_TRIM = 0.0         # 5번 미세 보정(도): 악수 자세인데 집게가 조금 비스듬하면 그 차이만큼
ROLL_ALIGN_MIN = 0.35    # 손바닥 법선의 그리퍼 축에 수직인 성분이 이보다 작으면(거의 나란하면) 5번 판단 보류
ROLL_BACKLASH = 6.0      # 손 돌림이 이 각도(도) 이내로 흔들리면 5번은 움직이지 않음
# 그리퍼: 벌린 만큼 비례 (닫을 땐 빠르게, 열 땐 조금 천천히)
GRIP_CLOSE_ALPHA, GRIP_OPEN_ALPHA = 0.6, 0.3
GRIP_ZERO = 10.0         # 필터 값이 이 아래면 완전히 닫힘(0)
GRIP_FREEZE_TWIST = 6.0  # 손목 비틀림이 프레임당 이 각도(도)보다 빠르면 그리퍼 값 유지 (돌릴 때 손가락 가림 오차)
GRIP_MODE = "hand"       # "hand": 다섯 손가락 전체 펴짐/쥠으로 그리퍼, "pinch": 엄지-검지 거리
# 팔 모양 모드(m 키): 사람 위팔/아래팔 각도로 로봇 2·3번을 직접 (손 위치 IK 대신). 사마귀 자세 -> 로봇 ∩자
SHAPE_MODE = False       # 첫 검증에서 옆으로 든 아래팔을 앞으로 든 것으로 해석 -> 기본 끔
K_UPPER, K_FORE = 0.80, 0.68   # 위팔/아래팔 길이 = 어깨 폭 x 이 비율 (화면에서 짧아 보이는 만큼 앞으로 들린 것으로 계산)
UPPER_MAP = (65.0, 1.05)       # 로봇 위팔각 = a + b x 사람 위팔각 (아래=0, 앞 수평=90, 위=180)
#  로봇 위팔은 90(앞 수평)~240(뒤)만 가능해 그대로 옮길 수 없음 -> 사람 앞 수평(사마귀) = 로봇 거의 수직(160)
GRIP_VISIBLE_MIN = 0.5   # 엄지-검지 거리 중 화면에 보이는 비율이 이보다 작으면(겹쳐 보이면) 그리퍼 값 유지
GRIP_OPEN_RATE = 50.0    # 그리퍼 여는 속도 제한 (0~100 단위/초): 완전히 여는 데 약 2초
GRIP_CLOSE_RATE = 300.0  # 닫는 속도 제한: 빠르게 (물건 잡을 때 늦지 않게)
# IK 전 손목 목표 위치 필터 (robo_mimic TargetSmoother: 관절만 거를 때 15도+ 튐 30회 -> 0회).
# beta는 시뮬레이션으로 맞춤: 4mm 떨림 -> 1.4mm, 손을 멈춘 뒤 지연 33ms (robo_mimic 값 0.1은 지연 233ms)
TARGET_MIN_CUTOFF, TARGET_BETA = 1.0, 5.0
TARGET_GLITCH = 0.05     # 목표가 한 프레임에 5cm 넘게 뛰면 오검출로 보고 직전 값 유지 (robo_mimic glitch guard)
TARGET_GLITCH_FRAMES = 2 # 단, 이 프레임 수보다 길게 이어지면 실제 움직임으로 인정
TWIST_JUMP = 40.0        # 손 비틀림이 한 프레임에 이보다 크게 바뀌면 오검출로 무시 (5프레임 지속되면 인정)
# 작업 공간 (base_link 기준, m): 바닥/몸체 충돌과 팔이 다 펴지는 특이점 방지
IK_POINT = "wrist_flex"   # IK가 맞추는 점: 손목 관절 (그리퍼 끝이면 손목 꺾을 때 팔이 보정하며 움직임)
Z_MIN, R_MIN, R_MAX = 0.05, 0.08, 0.26   # 손목 점 작업공간 (base 기준 m)
MIN_CUTOFF, BETA = 1.0, 0.05   # One Euro 필터 (떨림 vs 지연)
LOST_TIMEOUT = 0.3
RAW_COLS = ["pinch", "openness", "scale", "grip_vis", "pitch_raw", "roll_raw"]   # CSV에 같이 남기는 손 원본 측정값
SIM_START = {"shoulder_pan": 0.0, "shoulder_lift": -40.0, "elbow_flex": 40.0, "wrist_flex": 0.0, "wrist_roll": 0.0, "gripper": 50.0}


class OneEuro:
    """One Euro 필터: 느릴 땐 강하게 떨림 제거, 빠를 땐 지연 적게 (SO101_Human_Teleop 등에서 사용)."""
    def __init__(self, min_cutoff=MIN_CUTOFF, beta=BETA, d_cutoff=1.0):
        self.mc, self.beta, self.dc = min_cutoff, beta, d_cutoff
        self.x = self.dx = self.t = None

    @staticmethod
    def _a(cutoff, dt):
        r = 2 * np.pi * cutoff * dt
        return r / (r + 1)

    def __call__(self, x, t):
        x = np.asarray(x, float)
        if self.x is None:
            self.x, self.dx, self.t = x, np.zeros_like(x), t
            return x
        dt = max(t - self.t, 1e-3)
        dx = (x - self.x) / dt
        self.dx = self.dx + self._a(self.dc, dt) * (dx - self.dx)
        cutoff = self.mc + self.beta * np.abs(self.dx)
        self.x = self.x + self._a(cutoff, dt) * (x - self.x)
        self.t = t
        return self.x

    def reset(self):
        self.x = None


def hand_img3d(hand_img, w, h):
    """손 화면 랜드마크 -> 카메라 축 정렬 3D(픽셀 단위). z는 MediaPipe가 x와 같은 스케일로 주는 상대 깊이.
    hand_world_landmarks는 손등이 카메라를 향하거나 손끝이 카메라 쪽일 때 방향이 크게 틀려서
    (진단: 손끝을 바닥으로 해도 pitch +3) 방향 계산은 이 값을 씀."""
    return np.array([[p.x * w, p.y * h, p.z * w] for p in hand_img])


_depth_state = {"n": None, "t": -1.0}


def choose_depth_sign(pw, hw, t=None):
    """손 랜드마크 깊이(z)는 거울상으로 뒤집혀 나올 수 있음: 카메라 한 대로는 '손이 카메라 쪽을 가리킴'과
    '반대쪽을 가리킴'이 같은 2D 모양 (실측: 손 돌림이 -90 <-> +90으로 반복해서 뒤집혀 5번이 반 바퀴씩 돌았음).
    원본/z뒤집은 후보 중 손바닥 방향(손목->손가락 뿌리)이 팔뚝(Pose 팔꿈치->손목) 방향에 가까운 쪽을 고름.
    손목은 팔뚝에서 약 ±80도 이상 꺾이지 않으므로 강한 해부학적 조건이고, 팔뚝(25cm)은 Pose 손 점보다 안정적.
    직전 프레임(0.3초 이내)과 손바닥 법선이 이어지는 쪽에 약한 가산점."""
    fore = at.unit(pw[at.R_WRIST] - pw[at.R_ELBOW])
    recent = t is not None and _depth_state["n"] is not None and t - _depth_state["t"] < LOST_TIMEOUT
    best, best_s, best_n = hw, -np.inf, None
    for cand in (hw, hw * at.MIRROR_Z):
        d = at.unit(cand[[5, 9, 13, 17]].mean(axis=0) - cand[0])
        n = at.unit(np.cross(cand[5] - cand[0], cand[17] - cand[0]))
        s = float(np.dot(d, fore)) + (0.5 * float(np.dot(n, _depth_state["n"])) if recent else 0.0)
        if s > best_s:
            best, best_s, best_n = cand, s, n
    if t is not None:
        _depth_state.update(n=best_n, t=t)
    return best


def hand_frame(pw, hw, t=None):
    """사람 손 자세를 '사람 몸 기준 = 로봇 base 기준' 좌표(x 앞, y 왼쪽, z 위)로.
    반환: (R_palm, d_tip)
      R_palm 열 = [손바닥 방향(손목->손가락 뿌리), 손 옆 방향, 손바닥 법선] -> 손 돌림(5번) 계산용.
        손가락을 꺾어도 안 변함 (손끝 방향을 축으로 쓰면 손바닥 아래로 손가락을 80~90도 꺾을 때
        축과 손바닥 법선이 겹쳐 돌림이 -173~+175로 무작위가 됨 - 시뮬레이션/로그 확인)
      d_tip = 손끝 방향 -> 그리퍼 위아래 각(4번) 계산용.
    로봇 그리퍼와 같은 좌표계라 부호 규약이 자동으로 일치."""
    left, up, fwd = at.body_frame(pw)
    M = np.stack([fwd, left, up])                       # 카메라 좌표 -> 몸 기준 좌표 (오른손 좌표계)
    hw = choose_depth_sign(pw, hw, t)                    # 깊이 거울상 보정 (팔뚝 방향 기준)
    n_cam = at.unit(np.cross(hw[5] - hw[0], hw[17] - hw[0]))
    # 손끝 방향 = 손목 -> 손끝 '위치'(중지/약지/새끼 끝 평균. 엄지/검지는 그리퍼 조작으로 움직여 제외).
    # 손가락을 말면 손끝 위치가 서서히 움직여 각도도 연속으로 바뀜.
    # (이전: 손가락 방향/손바닥 방향을 펴진 정도로 섞음 -> 집을 때 손가락이 반쯤 말린 경계에서
    #  두 방향을 오가며 손끝 각이 +60 <-> -70으로 뒤집혀 4번이 ±80 한계 사이를 뜀 - 로그 확인)
    palm_dir = at.unit(hw[[9, 13, 17]].mean(axis=0) - hw[0])
    d_tip = at.unit(M @ (hw[[12, 16, 20]].mean(axis=0) - hw[0]))
    d_palm = at.unit(M @ palm_dir)
    side = at.unit(np.cross(M @ n_cam, d_palm))
    return np.column_stack([d_palm, side, np.cross(d_palm, side)]), d_tip


def pitch_of(d):
    """방향 벡터가 수평에서 위로 든 각(도). 몸 기준 좌표(z 위)."""
    return float(np.degrees(np.arctan2(d[2], np.hypot(d[0], d[1]))))


def hand_roll_abs(R_hand):
    """손 돌림 절대각(도): 손바닥이 사람 왼쪽을 보는 악수 자세 = 0.
    가리키는 축 d 기준 오른손 법칙: 오른손을 왼쪽으로 돌려 손바닥이 아래를 보면 약 -90, 위를 보면 약 +90.
    기준을 '왼쪽'으로 잡아 손이 위를 가리켜도 안 무너짐 (손이 정확히 좌우를 가리킬 때만 '위'로 대체)."""
    d, palm = R_hand[:, 0], R_hand[:, 2]
    ref = np.array([0.0, 1.0, 0.0]) - d[1] * d
    if np.linalg.norm(ref) < 0.3:
        ref = np.array([0.0, 0.0, 1.0]) - d[2] * d
    ref /= np.linalg.norm(ref)
    return float(np.degrees(np.arctan2(np.dot(np.cross(ref, palm), d), np.dot(ref, palm))))


def twist_about(R_rel, axis):
    """회전 R_rel 중 axis를 축으로 한 비틀림 각(도) (swing-twist 분해).
    손이 어느 방향을 가리켜도(수직 포함) 기준이 무너지지 않음."""
    x, y, z, w = Rotation.from_matrix(R_rel).as_quat()
    p = np.dot([x, y, z], axis)
    return float(at.wrap180(np.degrees(2 * np.arctan2(p, w))))


def _grip_cal():
    """다섯 손가락 판정 기준: hand_measure.py 측정값(gripper_calib.json)이 있으면 주먹/쫙 편 손 값, 없으면 기본값."""
    o_close, o_open, t_close, t_open = 0.86, 1.75, 0.85, 1.31
    cal = at.GRIP_CAL
    if cal and "measured" in cal and all(k in cal["measured"] for k in ("FIST", "OPEN")):
        mf, mo = cal["measured"]["FIST"], cal["measured"]["OPEN"]
        o_close, o_open = mf["openness"][2] + 0.05, mo["openness"][0] - 0.05
        t_close, t_open = mf["thumb"][2] + 0.03, mo["thumb"][0] - 0.03
    return o_close, o_open, t_close, t_open


GRIP_FINGERS = None


def grip_from_fingers(hw):
    """0(주먹)~1(쫙 편 손): 검지~새끼 펴짐 평균 80% + 엄지 벌림 20%. 거리 비율이라 손 방향/깊이 오차에 강함."""
    global GRIP_FINGERS
    if GRIP_FINGERS is None:
        GRIP_FINGERS = _grip_cal()
    o_close, o_open, t_close, t_open = GRIP_FINGERS
    m = at.hand_metrics(hw)
    f = np.clip((m["openness"] - o_close) / (o_open - o_close), 0, 1)
    t = np.clip((m["thumb"] - t_close) / (t_open - t_close), 0, 1)
    return float(0.8 * f + 0.2 * t)


def arm_shape_2d(pose_img, w, h, sh_px):
    """정면 화면 2D만으로 사람 오른팔 모양: (위팔각, 아래팔각) 도. 아래=0, 앞 수평=90, 위=180.
    마디가 화면에서 짧아 보이는 만큼 앞(카메라 쪽)으로 들린 것으로 계산 (깊이 추정 안 씀).
    마디 길이 = 어깨 폭 x K_UPPER/K_FORE (화면에서 그보다 길게 보이면 그 길이 사용)."""
    P = lambda i: np.array([pose_img[i].x * w, pose_img[i].y * h])
    if min(pose_img[i].visibility for i in (at.R_SHOULDER, at.R_ELBOW, at.R_WRIST)) < 0.5:
        return None
    angs = []
    for a, b, k in ((at.R_SHOULDER, at.R_ELBOW, K_UPPER), (at.R_ELBOW, at.R_WRIST, K_FORE)):
        v = P(b) - P(a)                                   # x 옆, y 아래 (px)
        L = max(k * sh_px, np.linalg.norm(v))
        fwd = np.sqrt(max(L ** 2 - v @ v, 0.0))           # 화면에 안 보이는 앞쪽 성분
        angs.append(float(np.degrees(np.arctan2(np.hypot(fwd, v[0]), v[1]))))   # 아래(+y)에서 벌어진 각
    return angs


def robot_shape_consts(kin):
    """로봇 2·3번 -> 팔 평면 각도 관계 (FK): 위팔각 = A_UP0 - lift, 팔꿈치 굽힘 = BEND0 + elbow."""
    def angles(lift, elbow):
        q = dict(shoulder_pan=0.0, shoulder_lift=lift, elbow_flex=elbow, wrist_flex=0.0, wrist_roll=0.0)
        s_, e_, w_ = (kin.fk(q, n)[:3, 3] for n in ("shoulder_lift", "elbow_flex", "wrist_flex"))
        ang = lambda v: np.degrees(np.arctan2(v[0], -v[2]))
        return ang(e_ - s_), ang(w_ - e_)
    up0, fo0 = angles(0.0, 0.0)
    return float(up0), float(up0 - fo0)


def deadband(x, width):
    """|x| < width 는 0, 그 밖은 width만큼 뺀 값 (0 근처 떨림 제거, 연속)."""
    return float(np.sign(x) * max(abs(x) - width, 0.0))


def stable_grip(g_raw, twist_rate, state, reliable=True, dt=1 / 25):
    """그리퍼 0~100: 벌린 만큼 비례.
    비대칭 EMA (닫을 땐 빠르게, 열 땐 조금 천천히) + GRIP_ZERO 미만은 완전히 닫힘.
    측정을 못 믿을 때는 값 유지: 손목을 빠르게 돌리는 중 / 엄지-검지가 화면에서 겹쳐 보일 때(reliable=False).
    출력 속도 제한: 여는 속도 GRIP_OPEN_RATE, 닫는 속도 GRIP_CLOSE_RATE(/초).
    (mediapipe-so101의 래칫 - 65 이상 5프레임이어야 열림 - 은 뺐음: 평소 손 벌림이 40~60이라
     실제 로그에서 손을 벌려도 72% 닫혀 있었음. 같은 로그 재생 시 이 방식은 7%)"""
    v = float(g_raw) * 100.0
    if state.get("ema") is None:
        state.update(ema=v, out=0.0 if v < GRIP_ZERO else v)
    if reliable and twist_rate <= GRIP_FREEZE_TWIST:
        a = GRIP_CLOSE_ALPHA if v < state["ema"] else GRIP_OPEN_ALPHA
        state["ema"] += a * (v - state["ema"])
    target = 0.0 if state["ema"] < GRIP_ZERO else state["ema"]
    rate = GRIP_OPEN_RATE if target > state["out"] else GRIP_CLOSE_RATE
    state["out"] += float(np.clip(target - state["out"], -rate * dt, rate * dt))
    return state["out"]


def pinch_visible(hw3):
    """엄지 끝-검지 끝 거리 중 화면(2D)에 보이는 비율. 손을 옆에서 보면 두 손가락이 앞뒤로 겹쳐
    거리 대부분이 깊이 방향이 되는데, MediaPipe 깊이는 부정확해서 이때 그리퍼 값이 틀어짐 (손이 화면 왼쪽일 때 실측)."""
    sep = hw3[4] - hw3[8]
    return float(np.linalg.norm(sep[:2]) / (np.linalg.norm(sep) + 1e-9))


def hand_screen(hand_img, hw, w, h):
    """손바닥 중심(픽셀, 거울 기준: 오른쪽 +) 과 손 축척(px/m).
    축척 = 손바닥(손목->검지/중지/약지/새끼 뿌리) 3D 벡터를 화면 2D로 옮기는 선형변환의 최대 특이값.
    평평한 손바닥은 어떻게 돌려도 한 방향 길이는 줄지 않아서, 손을 돌려도 축척이 거의 그대로 -> 앞뒤(깊이) 추정에 사용.
    (시뮬레이션: 손만 ±70도 돌릴 때 가짜 앞뒤 이동 90% 5.9cm, 손바닥 길이만 쓰던 이전 방식 24cm.
     Pose 어깨->손목 깊이는 이 카메라 배치에서 팔을 뻗을수록 오히려 줄어들어 못 씀 - 시연 녹화 재분석)"""
    P = np.array([[(1 - p.x) * w, p.y * h] for p in hand_img])
    center = P[[0, 5, 9, 13, 17]].mean(axis=0)
    idx = [5, 9, 13, 17]
    A = (hw[idx] - hw[0]).T                  # 3x4, m
    B = (P[idx] - P[0]).T                    # 2x4, px (거울 x지만 특이값은 같음)
    M = B @ np.linalg.pinv(A)
    scale = float(np.linalg.svd(M, compute_uv=False)[0])
    return center, scale


def clamp_workspace(p):
    p = p.copy()
    p[2] = max(p[2], Z_MIN)
    r = np.linalg.norm(p[:2])
    if r < R_MIN:
        p[:2] = p[:2] / (r + 1e-9) * R_MIN if r > 1e-6 else np.array([R_MIN, 0.0])
    d = np.linalg.norm(p - np.array([0, 0, 0.12]))   # 어깨 높이 근처 기준 구
    if d > R_MAX:
        c = np.array([0, 0, 0.12])
        p = c + (p - c) / d * R_MAX
    return p


def draw_info(img, lines, color=(255, 255, 255), y0=230):
    cv2.rectangle(img, (5, y0 - 22), (440, y0 + 24 * len(lines) - 10), (0, 0, 0), -1)
    for i, s in enumerate(lines):
        cv2.putText(img, s, (12, y0 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=None)
    ap.add_argument("--width", type=int, default=1920, help="카메라 해상도 (손이 클수록 MediaPipe 손 추정이 안정)")
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--robot", action="store_true")
    ap.add_argument("--port", default="COM3")
    ap.add_argument("--id", default=at.default_robot_id(), help="로봇 캘리브레이션 이름 (생략 시 자동)")
    ap.add_argument("--max-step", type=float, default=3.0, help="프레임당 관절 최대 이동(도)")
    ap.add_argument("--no-log", action="store_true")
    ap.add_argument("--engage", action="store_true", help="시작하자마자 연결 (테스트용)")
    ap.add_argument("--record", action="store_true",
                    help="시연 녹화: recordings/<시각>/ 에 video.avi(스켈레톤만 그린 화면) + data.csv(프레임 단위로 맞춤)")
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

    cap = at.open_camera(at.resolve_camera(args.camera), args.width, args.height)
    robot = None
    if args.robot:
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
        robot = SO101Follower(SO101FollowerConfig(port=args.port, id=args.id))
        try:
            at.connect_robot(robot)
        except Exception:
            cap.release()
            raise

    def read_robot():
        if robot:
            obs = robot.get_observation()
            return {j: float(obs[f"{j}.pos"]) for j in at.JOINTS}
        return dict(sim_q)

    sim_q = dict(SIM_START)
    goal = read_robot()              # 마지막으로 보낸(미리보기: 가상) 관절 명령
    actual = dict(goal)
    engaged = go_home = args.engage  # go_home: 다음 기준을 홈으로
    depth_key = 0.0                  # w/s로 누적한 앞뒤 이동(m), 기준을 새로 잡을 때마다 0
    ref = None                       # ref: 연결 순간의 손/로봇 기준
    # 손끝 각 필터: beta를 작게 (이전 0.05는 130도 점프를 그대로 통과시킴)
    f_hand, f_wrist, f_twist = OneEuro(), OneEuro(1.0, 0.005), OneEuro(MIN_CUTOFF * 1.5, BETA)
    pitch_state, pitch_cmd = {"v": None, "bad": 0}, {"v": None, "t": 0.0}
    f_target = OneEuro(TARGET_MIN_CUTOFF, TARGET_BETA)
    f_shape = OneEuro(1.0, 0.01)     # 팔 모양 각도 필터
    shape_mode = SHAPE_MODE
    A_UP0, BEND0 = robot_shape_consts(kin)
    glitch_state = {"prev": None, "bad": 0}
    twist_state, grip_state, tw_prev = {"v": None, "bad": 0, "out": None}, {}, None
    setup = {"palm_px": 0.0, "shoulders": False}
    pitch_lock = None                # p 키: 그리퍼 위아래 각 고정값(도). None이면 손끝 방향을 따라감
    roll_lock = None                 # r 키: 5번(손목 돌림) 고정값(도). None이면 손 돌림을 따라감
    last_seen, t0 = 0.0, time.monotonic()
    history, cmd, target_tip, ik_err, hand_log = [], {}, None, 0.0, {}
    rec_dir, rec_video = None, None
    if args.record:   # 녹화: data.csv의 n번째 행 = video.avi의 n번째 프레임
        rec_dir = at.HERE / "recordings" / time.strftime("%Y%m%d_%H%M%S")
        rec_dir.mkdir(parents=True)
        log = at.CsvLog(rec_dir / "data.csv", RAW_COLS)
        print(f"[record] {rec_dir}")
    else:
        log = None if args.no_log else at.CsvLog(at.HERE / "logs" / time.strftime("ee_%Y%m%d_%H%M%S.csv"), RAW_COLS)
    fps_t, fps_n, fps = time.monotonic(), 0, 0.0
    print(__doc__)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("프레임 읽기 실패")
                break
            now = time.monotonic()
            h, w = frame.shape[:2]
            img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            ts = int((now - t0) * 1000)
            pres, hres = pose.detect_for_video(img, ts), hands.detect_for_video(img, ts)

            hand_img = pose_img = None
            status = "no hand"
            meas = None
            # 카메라 배치 도우미: 손바닥(손목->중지 뿌리) 화면 크기, 양쪽 어깨 보이는지
            if pres.pose_landmarks:
                pl = pres.pose_landmarks[0]
                setup["shoulders"] = all(pl[i].visibility > 0.5 and 0 <= pl[i].x <= 1 and 0 <= pl[i].y <= 1
                                         for i in (at.L_SHOULDER, at.R_SHOULDER))
            if pres.pose_world_landmarks and hres.hand_landmarks:
                pose_img = pres.pose_landmarks[0]
                hi = at.pick_right_hand(hres, pose_img[at.R_WRIST])
                if hi is not None:
                    hand_img = hres.hand_landmarks[hi]
                    pw = np.array([[p.x, p.y, p.z] for p in pres.pose_world_landmarks[0]])
                    hw = np.array([[p.x, p.y, p.z] for p in hres.hand_world_landmarks[hi]])
                    center, scale = hand_screen(hand_img, hw, w, h)
                    hw3 = hand_img3d(hand_img, w, h)
                    R_hand, d_tip = hand_frame(pw, hw3, now)
                    pitch = pitch_of(d_tip)
                    # 손끝 각 튐 무시: 한 프레임 PITCH_JUMP 넘게 바뀌면 직전 값 유지 (5프레임 지속되면 인정)
                    if pitch_state["v"] is not None and abs(pitch - pitch_state["v"]) > PITCH_JUMP \
                            and pitch_state["bad"] < 5:
                        pitch, pitch_state["bad"] = pitch_state["v"], pitch_state["bad"] + 1
                    else:
                        pitch_state.update(v=pitch, bad=0)
                    # 앞뒤 = 손 축척(px/m) 변화: 카메라에 다가오면 커짐 (hand_screen 설명 참고)
                    hs = f_hand(np.array([center[0], center[1], np.log(scale)]), now)
                    setup["palm_px"] = float(np.hypot((hand_img[0].x - hand_img[9].x) * w, (hand_img[0].y - hand_img[9].y) * h))
                    sh_px = float(np.hypot((pose_img[at.L_SHOULDER].x - pose_img[at.R_SHOULDER].x) * w,
                                           (pose_img[at.L_SHOULDER].y - pose_img[at.R_SHOULDER].y) * h))
                    hm_ = at.hand_metrics(hw)
                    meas = {"cx": hs[0], "cy": hs[1], "logscale": hs[2], "sh_px": sh_px,
                            "pitch": float(f_wrist(np.array([pitch]), now)[0]),
                            "R": R_hand, "grip": grip_from_fingers(hw) if GRIP_MODE == "hand" else at.gripper_from_hand(hw),
                            "grip_vis": pinch_visible(hw3) if GRIP_MODE == "pinch" else 1.0, "shape": None}
                    shp = arm_shape_2d(pose_img, w, h, sh_px)
                    if shp is not None:
                        meas["shape"] = f_shape(np.array(shp), now)
                    raw_log = {"pinch": hm_["pinch"], "openness": hm_["openness"], "scale": scale, "grip_vis": meas["grip_vis"],
                               "pitch_raw": pitch, "roll_raw": hand_roll_abs(R_hand)}
                    status = "tracking"

            if meas is not None:
                if now - last_seen > LOST_TIMEOUT:
                    ref = None            # 손이 사라졌다 돌아옴 -> 기준 다시 잡기 (튐 방지)
                last_seen = now
            tracking = now - last_seen < LOST_TIMEOUT

            if engaged and meas is not None:
                if ref is None:
                    # SPACE로 연결: 그 순간 손 위치 = 로봇 홈 손목 점 (세션마다 같은 기준 -> 한쪽 한계로 밀리지 않음)
                    # 손이 잠깐 사라졌다 재등장: 그 순간 손 위치 = 로봇의 현재 손목 점 (튐 없이 이어서)
                    q_now = dict(goal)
                    q_ref = dict(HOME_Q, wrist_roll=q_now["wrist_roll"]) if go_home else q_now
                    go_home = False
                    ref = {"hand": meas, "q": q_now, "tip": kin.fk(q_ref, IK_POINT)[:3, 3],
                           # 화면 px -> m: 어깨 폭 기준 (연결 순간 손 축척은 튀면 배율이 2~5배 틀어짐)
                           "m_per_px": SHOULDER_M / max(meas["sh_px"], 1.0), "roll_sign": kin.roll_sign(q_now),
                           "home": q_ref is not q_now}
                    depth_key = 0.0
                    twist_state, tw_prev = {"v": None, "bad": 0, "out": None}, None
                    f_twist.reset()
                    f_target.reset()
                    glitch_state = {"prev": None, "bad": 0}
                    print("[clutch] 기준 설정, 로봇 손목 점(m):", ref["tip"].round(3))
                r = ref["hand"]
                mpp = ref["m_per_px"]
                move = {"right": (meas["cx"] - r["cx"]) * mpp,
                        "up": (r["cy"] - meas["cy"]) * mpp,
                        # 앞뒤: 기본은 w/s 키 누적값 (DEPTH_FROM_HAND면 손 축척: 다가온 거리 = f*(1/s_ref - 1/s))
                        "toward_cam": (deadband(CAM_F_PX * w / 1280 * (1.0 / np.exp(r["logscale"]) - 1.0 / np.exp(meas["logscale"])),
                                                DEPTH_DEADBAND) if DEPTH_FROM_HAND else depth_key / SCALE["toward_cam"])}
                # 원통 좌표 매핑: 좌우 -> 1번 회전각(받침대 중심 호), 앞뒤 -> 받침대에서의 거리, 상하 -> 높이.
                # (직선 매핑은 손목 x가 고정돼 좌우로 크게 움직여도 1번이 atan(y/18.6cm)만큼만 돌고 경계에 걸렸음 - 녹화 분석)
                tip0 = ref["tip"]
                az = np.arctan2(tip0[1], tip0[0]) + np.radians(PAN_DEG_PER_M * AXIS["right"][1] * move["right"])
                rad = np.hypot(tip0[0], tip0[1]) + AXIS["toward_cam"][1] * SCALE["toward_cam"] * move["toward_cam"]
                z = tip0[2] + AXIS["up"][1] * SCALE["up"] * move["up"]
                # IK 전에 목표 위치를 거름 (robo_mimic TargetSmoother) + 한 프레임 큰 점프는 오검출로 무시
                raw_tip = np.array([rad * np.cos(az), rad * np.sin(az), z])
                prev_raw = glitch_state.get("prev")
                if prev_raw is not None and np.linalg.norm(raw_tip - prev_raw) > TARGET_GLITCH \
                        and glitch_state["bad"] < TARGET_GLITCH_FRAMES:
                    raw_tip, glitch_state["bad"] = prev_raw, glitch_state["bad"] + 1
                else:
                    glitch_state["bad"] = 0
                glitch_state["prev"] = raw_tip
                target_tip = clamp_workspace(f_target(raw_tip, now))
                hand_log = {"shoulder_pan": move["right"] * 100, "shoulder_lift": move["up"] * 100,
                            "elbow_flex": move["toward_cam"] * 100, "wrist_flex": meas["pitch"]}

                # 1~3번: 손목 점 위치 IK / 4~5번: 그리퍼의 월드 기준 방향 = 연결 순간 방향 + 사람 손 방향 변화
                q_des, ik_err = kin.ik_position(target_tip, dict(goal), limits, IK_POINT)
                if shape_mode and meas["shape"] is not None:
                    # 팔 모양 모드: 1번 = 연결 순간 각 + 좌우 이동, 2번 = 위팔 각, 3번 = 아래팔이 사람과 같은 절대 방향
                    up_h, fo_h = meas["shape"]
                    a_up = UPPER_MAP[0] + UPPER_MAP[1] * up_h
                    q_des = dict(goal)
                    q_des["shoulder_pan"] = float(np.clip(ref["q"]["shoulder_pan"] if not ref.get("home") else 0.0, *limits["shoulder_pan"]))
                    q_des["shoulder_pan"] = float(np.clip(q_des["shoulder_pan"] + PAN_DEG_PER_M * move["right"], *limits["shoulder_pan"]))
                    q_des["shoulder_lift"] = float(np.clip(A_UP0 - a_up, *limits["shoulder_lift"]))
                    q_des["elbow_flex"] = float(np.clip((a_up - fo_h) - BEND0, *limits["elbow_flex"]))
                    ik_err = 0.0
                    hand_log.update(shoulder_lift=up_h, elbow_flex=fo_h)   # 팔 모양 모드: 사람 위팔/아래팔 각 기록
                # 절대 기준: 손 수평 = 그리퍼 수평. p로 고정하면 그 각도 유지 (레퍼런스들은 기본으로 고정)
                pitch_des = pitch_lock if pitch_lock is not None else PITCH_OFFSET + PITCH_GAIN * meas["pitch"]
                # 그리퍼 위아래 각 목표는 초당 PITCH_RATE도까지만 바뀜 (손끝을 따라 천천히)
                if pitch_cmd["v"] is None:
                    pitch_cmd["v"] = kin.gripper_pitch_roll(goal)[0]     # 지금 로봇 그리퍼 각에서 출발
                dt = max(now - pitch_cmd["t"], 1e-3) if pitch_cmd["t"] else 1 / 30
                pitch_cmd["v"] += float(np.clip(pitch_des - pitch_cmd["v"], -PITCH_RATE * dt, PITCH_RATE * dt))
                pitch_cmd["t"] = now
                q_des = kin.solve_wrist(q_des, pitch_cmd["v"], None, limits)
                # 5번: 로봇 집게가 닫히는 방향을 사람 손바닥 법선(손바닥이 향하는 방향)과 나란하게.
                #  악수 자세(손바닥 왼쪽) -> 좌우로 닫힘, 손바닥 아래 -> 상하로 닫힘. 기준 방향 없이 로봇 그리퍼의 실제 방향 기준이라
                #  손이 옆을 가리켜도 정의가 안 무너짐 (이전 '손끝 축 기준 각도'는 손끝이 좌우를 가리킬 때 -110 -> -176 -> +173으로
                #  넘어가 5번이 반 바퀴 돎 - 광각 제거 녹화 69~73초). 닫히는 방향은 앞뒤 구분 없는 '선'이라
                #  두 해 중 지금 각에 가까운 쪽을 골라 180도 뒤집힘이 원천적으로 없음.
                n_h = meas["R"][:, 2]
                d_g, c0 = kin.gripper_close_dir(dict(q_des, wrist_roll=0.0))
                n_p = n_h - np.dot(n_h, d_g) * d_g
                prev_roll = twist_state["v"] if twist_state.get("v") is not None else float(goal["wrist_roll"])
                raw_roll = prev_roll
                if np.linalg.norm(n_p) >= ROLL_ALIGN_MIN:      # 손바닥이 그리퍼 축과 거의 나란하면 판단 보류
                    n_p = n_p / np.linalg.norm(n_p)
                    ang = np.degrees(np.arctan2(np.dot(np.cross(c0, n_p), d_g), np.dot(c0, n_p)))
                    base = ang / ref["roll_sign"] + ROLL_TRIM
                    cands = [at.wrap180(base + k) for k in (0.0, 180.0)]
                    cands = [c for c in cands if limits["wrist_roll"][0] <= c <= limits["wrist_roll"][1]] or cands
                    raw_roll = min(cands, key=lambda c: abs(c - prev_roll))
                if twist_state.get("v") is None:
                    twist_state.update(v=raw_roll, bad=0)
                if abs(raw_roll - twist_state["v"]) > TWIST_JUMP and twist_state["bad"] < 5:
                    twist_state["bad"] += 1                     # 한 프레임 큰 점프 = 오검출: 직전 값 유지 (5프레임 지속되면 인정)
                else:
                    twist_state["v"], twist_state["bad"] = raw_roll, 0
                tw_f = float(f_twist(np.array([twist_state["v"]]), now)[0])
                if twist_state.get("out") is None:              # 백래시: ROLL_BACKLASH 이내 흔들림은 무시
                    twist_state["out"] = tw_f
                gap = tw_f - twist_state["out"]
                if abs(gap) > ROLL_BACKLASH:
                    twist_state["out"] += gap - np.sign(gap) * ROLL_BACKLASH
                hand_log.update(wrist_roll=raw_roll, gripper=meas["grip"] * 100)
                q_des["wrist_roll"] = float(np.clip(twist_state["out"], *limits["wrist_roll"]))
                if roll_lock is not None:   # r 키: 손목 돌림 고정 (손 돌림 추정이 불안정할 때)
                    q_des["wrist_roll"] = roll_lock
                g = stable_grip(meas["grip"], abs(twist_state["v"] - tw_prev) if tw_prev is not None else 0.0, grip_state,
                                reliable=meas["grip_vis"] >= GRIP_VISIBLE_MIN, dt=dt)
                tw_prev = twist_state["v"]
                q_des["gripper"] = 100.0 - g if GRIPPER_INVERT else g
                cmd = q_des
                for j in at.JOINTS:     # 프레임당 이동 제한 (직전 명령 기준)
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
            tip_actual = kin.fk(actual, IK_POINT)[:3, 3]

            raw_frame = frame.copy()     # 캡처/녹화용 원본 (스켈레톤 그리기 전)
            if rec_dir is not None:   # 원본 화면 저장 (스켈레톤/표 없이: 분석 때 MediaPipe 재실행 가능, 로봇도 안 가림)
                small = cv2.resize(cv2.flip(frame, 1), (1280, 720))
                if rec_video is None:
                    # MJPG AVI: 프로그램이 강제 종료돼도 앞부분은 읽을 수 있음 (mp4는 정상 종료해야만 열림)
                    rec_video = cv2.VideoWriter(str(rec_dir / "video.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 25, (1280, 720))
                rec_video.write(small)
            at.draw(frame, pose_img, hand_img)
            view = cv2.flip(frame, 1)
            fps_n += 1
            if now - fps_t > 1:
                fps, fps_n, fps_t = fps_n / (now - fps_t), 0, now
            t_rel = now - t0
            history.append((t_rel, {"target": dict(cmd), "actual": dict(actual)}))
            while history and t_rel - history[0][0] > at.PLOT_SECONDS:
                history.pop(0)
            if log:
                # human_* 열 재사용: pan=손 오른쪽 이동(cm), lift=위 이동(cm), elbow=카메라쪽 이동(cm),
                # wrist_flex=손 pitch(도), wrist_roll=손 돌림(도, 악수자세=0), gripper=손 벌림(0~100)
                log.write(t_rel, engaged, tracking, hand_log, cmd, goal if engaged else {}, actual,
                          raw_log if meas is not None else {})
            at.draw_panel(view, {}, {"_": 0}, cmd, engaged, True,
                          f"{status} | {fps:.0f}fps{'' if robot else ' | SIM'}", actual)
            info = [f"wrist actual (cm): x{tip_actual[0]*100:6.1f} y{tip_actual[1]*100:6.1f} z{tip_actual[2]*100:6.1f}"]
            target_px = HAND_PX_TARGET * w
            info.append(f"camera setup: palm {setup['palm_px']:.0f}px (target>={target_px:.0f}) "
                        f"{'OK' if setup['palm_px'] >= target_px else 'SMALL'} | shoulders {'OK' if setup['shoulders'] else 'MISSING'}")
            if target_tip is not None and engaged:
                info.append(f"wrist target (cm): x{target_tip[0]*100:6.1f} y{target_tip[1]*100:6.1f} z{target_tip[2]*100:6.1f}")
                info.append(f"IK error: {ik_err*100:.1f} cm" + ("  (out of reach)" if ik_err > 0.01 else ""))
            info.append(f"gripper pitch: {'LOCKED %.0f deg (p: release)' % pitch_lock if pitch_lock is not None else 'follow fingertips (p: lock)'}")
            info.append(f"wrist roll: {'LOCKED %.0f deg (r: release)' % roll_lock if roll_lock is not None else 'follow hand (r: lock)'}")
            info.append(f"arm mode: {'SHAPE (upper/fore arm angles)' if shape_mode else 'POSITION (wrist IK)'} (m: switch) | gripper: {GRIP_MODE}")
            if not engaged:
                info.append("SPACE: engage (current hand position = robot home)")
            draw_info(view, info)
            at.draw_plots(view, history, lim)
            cv2.imshow("SO-101 EE teleop", view)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key in (ord("w"), ord("s")) and engaged:   # 로봇 손목 앞(w)/뒤(s) 이동
                depth_key += DEPTH_KEY_STEP if key == ord("w") else -DEPTH_KEY_STEP
                print(f"[depth] 앞뒤 {depth_key * 100:+.0f}cm")
            if key in (ord("1"), ord("2"), ord("3")):   # 자세 캡처: 원본/화면 + 텔레옵이 보낸 로봇 값
                import json
                cdir = at.HERE / "captures"
                cdir.mkdir(exist_ok=True)
                n = "teleop_" + chr(key)
                cv2.imwrite(str(cdir / f"{n}.jpg"), cv2.flip(raw_frame, 1))
                cv2.imwrite(str(cdir / f"{n}_view.jpg"), view)
                shp = meas.get("shape") if meas is not None else None
                (cdir / f"{n}.json").write_text(json.dumps({
                    "time": time.strftime("%H:%M:%S"), "mode": "shape" if shape_mode else "position",
                    "human": {**({k: float(v) for k, v in raw_log.items()} if meas is not None else {}),
                              "upper_arm_deg": float(shp[0]) if shp is not None else None,
                              "forearm_deg": float(shp[1]) if shp is not None else None, "hand_log": hand_log},
                    "robot_target": cmd, "robot_actual": actual}, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
                print(f"[capture {n}] 저장: actual {({j: round(v, 1) for j, v in actual.items()})}")
            if key == ord("m"):
                shape_mode = not shape_mode
                print("[mode]", "팔 모양 모드 (위팔/아래팔 각도 -> 2·3번)" if shape_mode else "손 위치 모드 (손목 점 IK)")
            if key == ord("r"):
                if roll_lock is None:
                    roll_lock = float(goal["wrist_roll"])           # 지금 로봇 손목 돌림 각을 고정
                    print(f"[roll] 고정: {roll_lock:.1f}도")
                else:
                    roll_lock = None
                    print("[roll] 손 돌림 따라가기")
            if key == ord("p"):
                if pitch_lock is None:
                    pitch_lock = kin.gripper_pitch_roll(goal)[0]   # 지금 로봇 그리퍼 위아래 각을 고정
                    print(f"[pitch] 고정: {pitch_lock:.1f}도")
                else:
                    pitch_lock = None
                    print("[pitch] 손끝 방향 따라가기")
            if key == ord(" "):
                engaged = not engaged
                ref = None
                f_hand.reset()
                f_wrist.reset()
                f_twist.reset()
                pitch_state, pitch_cmd = {"v": None, "bad": 0}, {"v": None, "t": 0.0}
                if engaged:
                    goal = read_robot()   # 현재 로봇 자세에서 출발 (프레임당 이동 제한으로 홈 쪽으로 천천히)
                    go_home = True
                print("[clutch]", "연결" if engaged else "해제 (로봇은 그 자리 유지)")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        pose.close()
        hands.close()
        if log:
            log.close()
        if rec_video is not None:
            rec_video.release()
            print(f"[record] 저장 완료: {rec_dir}")
        if robot:
            robot.disconnect()


if __name__ == "__main__":
    main()
