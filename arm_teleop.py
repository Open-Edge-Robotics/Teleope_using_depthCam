"""웹캠(Osmo) + MediaPipe Pose/Hand -> SO-101 팔로워 텔레옵.

  모터1 shoulder_pan  <- 오른팔 좌우 (어깨->손목 수평 방향)
  모터2 shoulder_lift <- 오른쪽 어깨 상하 (위팔 들어올린 각)
  모터3 elbow_flex    <- 팔꿈치 굽힘
  모터4 wrist_flex    <- 손목 위아래 꺾기
  모터5 wrist_roll    <- 손목 돌리기
  모터6 gripper       <- 엄지-검지 벌림

실행:
  python arm_teleop.py                 # 미리보기만 (로봇에 안 보냄)
  python arm_teleop.py --robot         # 실제 로봇 연결 (SPACE로 전송 시작/정지)
키:
  n     : 기준 자세 등록 (로봇 캘리브레이션 중간 자세를 흉내 낸 상태에서 1초 유지)
  r     : 가동범위 기록 15초 (관절마다 양쪽 끝까지) -> 사람 범위를 로봇 캘리브레이션 범위에 맞춤
  s     : 화면 + 계산값 저장 (debug/snap_*.jpg/.json, 문제 진단용)
  SPACE : 로봇 전송 ON/OFF (--robot 일 때, 시작은 항상 OFF)
  q/ESC : 종료
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from hand_measure import OUT_PATH as GRIP_CAL_PATH
from hand_measure import hand_metrics

HERE = Path(__file__).parent
CALIB_PATH = HERE / "arm_calib.json"
ROBOT_CALIB = Path.home() / ".cache/huggingface/lerobot/calibration/robots/so_follower"

ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
JOINTS = ARM_JOINTS + ["gripper"]

# 방향이 반대로 움직이면 해당 관절 부호를 -1로, 너무 크게/작게 움직이면 배율 조정
SIGN = {"shoulder_pan": 1, "shoulder_lift": -1, "elbow_flex": 1, "wrist_flex": -1, "wrist_roll": 1}
# elbow 1.8: MediaPipe 3D가 팔꿈치 굽힘 변화를 실제의 약 절반으로 추정 (측정: 2D 65도 변화 -> 3D 27도)
GAIN = {"shoulder_pan": 1.0, "shoulder_lift": 1.0, "elbow_flex": 1.8, "wrist_flex": 1.0, "wrist_roll": 1.0}
GRIPPER_INVERT = False          # 손을 벌렸는데 그리퍼가 닫히면 True
PINCH_RANGE = (0.25, 1.2)       # (엄지-검지 거리 / 손 길이): 붙임 ~ 최대로 벌림 (gripper_calib.json 없을 때)
GRIP_CAL = json.loads(GRIP_CAL_PATH.read_text()) if GRIP_CAL_PATH.exists() else None
LIMIT_MARGIN = 5.0              # 로봇 관절 한계에서 남길 여유(도)
PAN_MIN_HORIZONTAL = 0.08       # 팔이 수직에 가까우면(수평 성분 < 8cm) pan 값 유지
EMA_ALPHA = 0.35
ANGULAR = ("shoulder_pan", "wrist_flex", "wrist_roll")   # atan2 기반: ±180 경계 처리 필요
JUMP_LIMIT = 45.0     # 손목이 한 프레임에 이보다 크게 바뀌면 오검출로 보고 무시
JUMP_CONFIRM = 5      # 단, 같은 쪽 값이 이 프레임 수만큼 계속되면 실제 움직임으로 인정
RANGE_SECONDS = 15.0  # 'r' 가동범위 기록 시간
MIN_RANGE = 10.0      # 기준자세에서 한 방향으로 이보다 덜 움직이면 범위 매핑 안 함(배율 폭주 방지)
MAX_RANGE_GAIN = 3.0  # 범위 매핑 배율 상한
ROBOT_USE_RANGE = {"wrist_roll": 90.0}   # 로봇 쪽 사용 범위 상한(도): 손목 롤은 ±90까지만
POSE_LOST_TIMEOUT = 0.3

# MediaPipe Pose index
R_SHOULDER, L_SHOULDER, R_ELBOW, R_WRIST = 12, 11, 14, 16
R_PINKY, R_INDEX = 18, 20
CALIB_VERSION = 4   # 계산 방식이 바뀌면 올림 -> 예전 기준 자세는 무효


def unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else v


def angle_deg(u, v):
    return float(np.degrees(np.arccos(np.clip(np.dot(unit(u), unit(v)), -1, 1))))


L_HIP, R_HIP = 23, 24
DEBUG_DIR = HERE / "debug"
DBG_POINTS = {"l_shoulder": 11, "r_shoulder": 12, "r_elbow": 14, "r_wrist": 16, "r_pinky": 18, "r_index": 20, "l_hip": 23, "r_hip": 24}


def body_frame(pw):
    """카메라 좌표 -> 사람 몸 기준 (left, up, fwd).
    up은 카메라 y축이 아니라 몸통(엉덩이 중심->어깨 중심) 방향: 카메라가 기울어져도 영향 없음."""
    up = unit((pw[L_SHOULDER] + pw[R_SHOULDER]) / 2 - (pw[L_HIP] + pw[R_HIP]) / 2)
    left = pw[L_SHOULDER] - pw[R_SHOULDER]
    left = unit(left - np.dot(left, up) * up)
    return left, up, np.cross(left, up)


MIRROR_Z = np.array([1.0, 1.0, -1.0])
_last_hand = {}   # 직전 프레임의 (h, n): 거울상 판정 연속성용


def hand_vectors(pw, hw):
    """손 방향 h(손목->손가락)와 손바닥 법선 n (카메라 좌표).
    Hand 모델(21점)은 정밀하지만 좌/우손 판정이 바뀌면 깊이(z)가 거울상으로 뒤집힘.
    원본/z뒤집은 후보 중 Pose 손 점(거칠지만 팔과 일관)과 직전 프레임에 더 맞는 쪽을 고른다."""
    wr = pw[R_WRIST]
    h_pose = unit((pw[R_INDEX] + pw[R_PINKY]) / 2 - wr)
    n_pose = unit(np.cross(pw[R_INDEX] - wr, pw[R_PINKY] - wr))
    if hw is None:
        _last_hand.clear()
        return h_pose, n_pose
    best, best_score = None, -np.inf
    for cand in (hw, hw * MIRROR_Z):
        h, n = unit(cand[9] - cand[0]), unit(np.cross(cand[5] - cand[0], cand[17] - cand[0]))
        score = np.dot(h, h_pose) + np.dot(n, n_pose)
        if _last_hand:   # 프레임 사이에 손이 갑자기 거울상으로 바뀌는 건 오판정
            score += 2.0 * (np.dot(h, _last_hand["h"]) + np.dot(n, _last_hand["n"]))
        if score > best_score:
            best, best_score = (h, n), score
    _last_hand.update(h=best[0], n=best[1])
    return best


def human_angles(pw, hw, prev, frame=None):
    """pw: pose world (33,3), hw: hand world (21,3) 또는 None. 단위: 도 / gripper 0~1.
    frame: 기준 자세 때 저장한 (left, up, fwd). 매 프레임 추정보다 안정적."""
    left, up, fwd = frame if frame is not None else body_frame(pw)
    sh, el, wr = pw[R_SHOULDER], pw[R_ELBOW], pw[R_WRIST]
    upper, fore = el - sh, wr - el
    out = {}

    # 1) pan: 어깨->손목 벡터의 수평 방향 (정면=0, 사람 오른쪽=+)
    reach = wr - sh
    horiz = np.array([np.dot(reach, fwd), np.dot(reach, left)])
    if np.linalg.norm(horiz) > PAN_MIN_HORIZONTAL:
        out["shoulder_pan"] = float(np.degrees(np.arctan2(-horiz[1], horiz[0])))
    else:
        out["shoulder_pan"] = prev.get("shoulder_pan", 0.0)

    # 2) lift: 위팔이 아래 방향에서 들린 각 (차렷=0, 수평=90)
    out["shoulder_lift"] = angle_deg(upper, -up)
    # 3) elbow: 팔꿈치 굽힘 (쭉 폄=0)
    out["elbow_flex"] = angle_deg(upper, fore)

    # 4,5) 손목: 손이 안 보이면 직전 값 유지 (거친 Pose 손 점으로 바꾸면 값이 튐)
    if hw is None:
        for k in ("wrist_flex", "wrist_roll", "gripper"):
            out[k] = prev.get(k, 0.0)
        return out
    b = unit(fore)
    h, n = hand_vectors(pw, hw)
    n_perp = unit(n - np.dot(n, b) * b)
    out["wrist_flex"] = float(np.degrees(np.arctan2(np.dot(h, n_perp), np.dot(h, b))))
    # roll 기준: 팔꿈치가 굽어 있으면 위팔 방향(해부학적 회내/회외), 펴져 있으면 몸 위쪽
    ref = -upper if out["elbow_flex"] > 25 else up
    ref = ref - np.dot(ref, b) * b
    if np.linalg.norm(ref) < 1e-3:
        ref = fwd - np.dot(fwd, b) * b
    ref = unit(ref)
    out["wrist_roll"] = float(np.degrees(np.arctan2(np.dot(np.cross(ref, n_perp), b), np.dot(ref, n_perp))))

    out["gripper"] = gripper_from_hand(hw)
    return out


def gripper_from_hand(hw):
    """0(닫힘)~1(열림). gripper_calib.json(hand_measure.py로 측정)이 있으면 다섯 손가락 기반 임계값:
    주먹이면 0, 엄지-검지 거리가 닫힘 임계값 이하면 0(닿아 있을 때 흔들림 제거), 열림 임계값 이상이면 1."""
    m = hand_metrics(hw)
    if GRIP_CAL:
        # 엄지-검지 거리만 사용 (원래 요구사항). '주먹이면 닫힘' 판정은 뺐음: 편하게 둔 손의 손가락 펴짐(약 1.2)이
        # 주먹 기준(1.11)과 거의 같아 손가락을 조금만 오므려도 그리퍼가 완전히 닫혔음
        lo, hi = GRIP_CAL["pinch_close"], GRIP_CAL["pinch_open"]
    else:
        lo, hi = PINCH_RANGE
    return float(np.clip((m["pinch"] - lo) / (hi - lo), 0, 1))


def wrap180(a):
    return (a + 180.0) % 360.0 - 180.0


def default_robot_id():
    """--id 생략 시: my_follower.json이 있으면 그것, 없으면 캘리브레이션 파일이 하나뿐일 때 그 이름 (PC마다 이름이 다름)."""
    found = sorted(p.stem for p in ROBOT_CALIB.glob("*.json"))
    if "my_follower" in found or len(found) != 1:
        return "my_follower"
    return found[0]


def load_robot_limits(robot_id):
    path = ROBOT_CALIB / f"{robot_id}.json"
    lim = {j: 90.0 for j in ARM_JOINTS}
    if path.exists():
        cal = json.loads(path.read_text())
        for j in ARM_JOINTS:
            half = (cal[j]["range_max"] - cal[j]["range_min"]) / 2 * 360 / 4095
            lim[j] = max(half - LIMIT_MARGIN, 0.0)
    else:
        print(f"[warn] {path} 없음 -> 관절 한계 ±90도로 가정")
    return lim


def human_delta(human, neutral, j):
    d = human[j] - neutral.get(j, 0.0)
    return wrap180(d) if j in ANGULAR else d


def to_robot(human, neutral, limits, ranges=None):
    """사람 각도 -> 로봇 각도(LeRobot degrees, 0=캘리브레이션 범위 중간).
    ranges가 있으면 사람 가동범위를 로봇 캘리브레이션 범위에 방향별로 선형 매핑:
      사람 기준자세 -> 로봇 0, 사람 최대(+) -> 로봇 +한계, 사람 최소(-) -> 로봇 -한계 (SIGN 적용)
    없으면 GAIN 배율 사용."""
    ranges = ranges or {}
    cmd = {}
    for j in ARM_JOINTS:
        d = human_delta(human, neutral, j)
        if j in ranges:
            lo, hi = ranges[j]
            # 방향별 배율 = 로봇 사용범위 / 사람 범위, 단 MAX_RANGE_GAIN 이하 (작은 흔들림 증폭 방지)
            use = min(limits[j], ROBOT_USE_RANGE.get(j, limits[j]))
            g_pos = min(use / hi, MAX_RANGE_GAIN)
            g_neg = min(use / -lo, MAX_RANGE_GAIN)
            scaled = d * (g_pos if d >= 0 else g_neg)
        else:
            scaled = GAIN[j] * d
        cmd[j] = float(np.clip(SIGN[j] * scaled, -limits[j], limits[j]))
    g = human["gripper"]
    if "gripper" in ranges and not GRIP_CAL:   # 임계값 측정이 없을 때만: 기록한 벌림 범위 -> 0~100
        lo, hi = ranges["gripper"]
        g = (g - lo) / (hi - lo)
    g = float(np.clip(g, 0, 1)) * 100.0
    cmd["gripper"] = 100.0 - g if GRIPPER_INVERT else g
    return cmd


def compute_ranges(samples):
    """범위 기록 샘플 -> 관절별 (min, max). 순간 튐 제외 위해 2/98 백분위.
    한 방향 움직임이 MIN_RANGE보다 작으면 그 관절은 GAIN 방식으로 둠."""
    ranges, skipped = {}, []
    for j in ARM_JOINTS:
        v = np.array([s[j] for s in samples if j in s])
        if len(v) < 30:
            skipped.append(j)
            continue
        lo, hi = np.percentile(v, 2), np.percentile(v, 98)
        if -lo < MIN_RANGE or hi < MIN_RANGE:
            skipped.append(j)
            continue
        ranges[j] = (float(lo), float(hi))
    g = np.array([s["gripper"] for s in samples if "gripper" in s])
    if len(g) >= 30 and np.percentile(g, 98) - np.percentile(g, 2) > 0.2:
        ranges["gripper"] = (float(np.percentile(g, 2)), float(np.percentile(g, 98)))
    else:
        skipped.append("gripper")
    return ranges, skipped


def pick_right_hand(hand_res, pose_img_wrist):
    """사람 오른손 = 이미지에서 Pose 오른쪽 손목과 가장 가까운 손."""
    best, best_d = None, 0.15
    for i, lms in enumerate(hand_res.hand_landmarks):
        d = np.hypot(lms[0].x - pose_img_wrist.x, lms[0].y - pose_img_wrist.y)
        if d < best_d:
            best, best_d = i, d
    return best


def connect_robot(robot, tries=3):
    """LeRobot 연결 재시도: 모터 '힘 켜기' 쓰기를 한 번만 시도해서, USB가 잠깐 바쁠 때(RealSense 시작 직후 등)
    응답 하나만 놓쳐도 실패함 (실측: id 2 'There is no status packet'). 끊고 잠깐 쉬었다 다시."""
    import time as _t
    for i in range(tries):
        try:
            robot.connect(calibrate=False)
            return
        except Exception as e:
            print(f"[robot] 연결 실패 ({i + 1}/{tries}): {str(e)[:80]}")
            try:
                if robot.bus.is_connected:
                    robot.bus.disconnect(disable_torque=False)
            except Exception:
                pass
            if i == tries - 1:
                raise
            _t.sleep(1.0)


def resolve_camera(idx):
    """--camera 미지정 시 이름으로 Osmo 찾기 (인덱스는 연결 순서에 따라 바뀜)."""
    if idx is not None:
        return idx
    from find_osmo import find_osmo
    found = find_osmo()
    if not found:
        raise RuntimeError("Osmo 웹캠을 찾지 못했습니다. USB 연결 + 웹캠 모드 확인, 또는 --camera N 지정")
    print(f"[camera] {found[1]} -> index {found[0]}")
    return found[0]


def open_camera(idx, w, h):
    cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
    cap.set(cv2.CAP_PROP_FPS, 30)
    if not (cap.isOpened() and cap.read()[0]):
        cap.release()
        raise RuntimeError(f"카메라 {idx} 열기 실패. 다른 프로그램(이전에 띄운 arm_teleop.py 미리보기, "
                           "lerobot-teleoperate, find_osmo.py 등)이 카메라를 쓰고 있는지 확인하세요.")
    return cap


def draw(frame, pose_img, hand_img):
    h, w = frame.shape[:2]
    px = lambda p: (int(p.x * w), int(p.y * h))
    if pose_img:
        for a, b in [(L_SHOULDER, R_SHOULDER), (R_SHOULDER, R_ELBOW), (R_ELBOW, R_WRIST)]:
            cv2.line(frame, px(pose_img[a]), px(pose_img[b]), (0, 255, 0), 4)
        for i in (L_SHOULDER, R_SHOULDER, R_ELBOW, R_WRIST):
            cv2.circle(frame, px(pose_img[i]), 7, (0, 0, 255), -1)
    if hand_img:
        for c in vision.HandLandmarksConnections.HAND_CONNECTIONS:
            cv2.line(frame, px(hand_img[c.start]), px(hand_img[c.end]), (255, 200, 0), 2)
        cv2.line(frame, px(hand_img[4]), px(hand_img[8]), (0, 255, 255), 3)


def draw_panel(img, human, neutral, cmd, armed, robot_on, status, actual=None):
    actual = actual or {}
    rows = [f"{'joint':<14}{'human':>8}{'target':>8}{'actual':>8}"]
    for j in JOINTS:
        hv = human.get(j, float("nan"))
        hv = hv * 100 if j == "gripper" else (human_delta(human, neutral, j) if j in human else hv)
        rows.append(f"{j:<14}{hv:>8.1f}{cmd.get(j, float('nan')):>8.1f}{actual.get(j, float('nan')):>8.1f}")
    cv2.rectangle(img, (5, 5), (440, 30 + 24 * len(rows)), (0, 0, 0), -1)
    for i, r in enumerate(rows):
        cv2.putText(img, r, (12, 28 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    mode = ("SENDING" if armed else "PAUSED (SPACE)") if robot_on else "PREVIEW (no robot)"
    color = (0, 0, 255) if armed else (0, 255, 255)
    cv2.putText(img, f"{mode} | {status}", (12, img.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    if not neutral:
        cv2.putText(img, "Press 'n' in neutral pose to calibrate", (12, img.shape[0] - 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)


PLOT_SECONDS = 5.0


def draw_plots(img, history, limits):
    """오른쪽에 관절별 최근 5초: 노랑=target(사람 팔에서 계산), 하늘=actual(SO-101 실제)."""
    h, w = img.shape[:2]
    pw, ph, gap = 300, (h - 70) // len(JOINTS) - 6, 6
    x0 = w - pw - 10
    t_now = history[-1][0] if history else 0.0
    for r, j in enumerate(JOINTS):
        y0 = 10 + r * (ph + gap)
        cv2.rectangle(img, (x0, y0), (x0 + pw, y0 + ph), (30, 30, 30), -1)
        lo, hi = (0.0, 100.0) if j == "gripper" else (-limits[j] - 5, limits[j] + 5)
        ymap = lambda v: int(y0 + ph - (np.clip(v, lo, hi) - lo) / (hi - lo) * ph)
        if lo < 0 < hi:
            cv2.line(img, (x0, ymap(0)), (x0 + pw, ymap(0)), (80, 80, 80), 1)
        for key, color in (("target", (0, 220, 255)), ("actual", (255, 200, 0))):
            pts = [(int(x0 + pw - (t_now - t) / PLOT_SECONDS * pw), ymap(d[key][j]))
                   for t, d in history if j in d[key] and t_now - t <= PLOT_SECONDS]
            if len(pts) > 1:
                cv2.polylines(img, [np.array(pts, np.int32)], False, color, 2)
        last = history[-1][1] if history else {"target": {}, "actual": {}}
        tv, av = last["target"].get(j, float("nan")), last["actual"].get(j, float("nan"))
        cv2.putText(img, f"{j}  T{tv:6.1f} A{av:6.1f}", (x0 + 4, y0 + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
    cv2.putText(img, "yellow=target  cyan=actual", (x0, h - 50), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)


class CsvLog:
    """프레임마다 사람 각도(기준 대비) / target / 전송한 goal / SO-101 actual 기록 -> 튜닝 분석용.
    extra_cols: 추가로 기록할 원본 측정값 열 이름 (write의 extra dict에서 채움)."""
    def __init__(self, path, extra_cols=()):
        path.parent.mkdir(exist_ok=True)
        self.f = open(path, "w", encoding="utf-8", newline="")
        self.extra_cols = list(extra_cols)
        cols = ["t", "armed", "tracking"] + [f"{p}_{j}" for p in ("human", "target", "goal", "actual") for j in JOINTS]
        self.f.write(",".join(cols + [f"x_{c}" for c in self.extra_cols]) + "\n")
        print(f"[log] {path}")

    def write(self, t, armed, tracking, human_rel, target, goal, actual, extra=None):
        vals = [f"{t:.3f}", str(int(armed)), str(int(tracking))]
        for d in (human_rel, target, goal, actual):
            vals += [f"{d[j]:.2f}" if j in d else "" for j in JOINTS]
        extra = extra or {}
        vals += [f"{extra[c]:.4f}" if c in extra else "" for c in self.extra_cols]
        self.f.write(",".join(vals) + "\n")

    def close(self):
        self.f.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=None, help="카메라 인덱스 (생략 시 Osmo 자동 탐색)")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--robot", action="store_true", help="실제 팔로워에 명령 전송")
    ap.add_argument("--port", default="COM3")
    ap.add_argument("--id", default=default_robot_id(), help="로봇 캘리브레이션 이름 (생략 시 자동)")
    ap.add_argument("--max-step", type=float, default=5.0, help="스텝당 최대 이동 각(도)")
    ap.add_argument("--no-log", action="store_true", help="logs/*.csv 기록 끄기")
    args = ap.parse_args()

    neutral = json.loads(CALIB_PATH.read_text()) if CALIB_PATH.exists() else {}
    body = neutral.pop("_body_frame", None)
    body = tuple(np.array(v) for v in body) if body and len(body) == 3 else None
    ranges = {j: tuple(v) for j, v in neutral.pop("_ranges", {}).items()}
    if CALIB_PATH.exists() and (neutral.pop("_version", None) != CALIB_VERSION or body is None):
        neutral, body, ranges = {}, None, {}   # 계산 방식이 바뀐 예전 기준 자세 -> 다시 등록 필요
        print("[calib] 계산 방식이 바뀌었습니다. 'n'으로 기준 자세를 다시 등록하세요.")
    limits = load_robot_limits(args.id)
    print("[calib] 가동범위 매핑:", {j: tuple(round(x, 1) for x in v) for j, v in ranges.items()} or "없음 ('r'로 기록)")

    def save_calib():
        CALIB_PATH.write_text(json.dumps({**neutral, "_body_frame": [v.tolist() for v in body],
                                          "_ranges": ranges, "_version": CALIB_VERSION}, indent=2))

    pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(HERE / "models/pose_landmarker_full.task")),
        running_mode=vision.RunningMode.VIDEO, num_poses=1,
        min_pose_detection_confidence=0.5, min_tracking_confidence=0.5))
    hands = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(HERE / "models/hand_landmarker.task")),
        running_mode=vision.RunningMode.VIDEO, num_hands=2,
        min_hand_detection_confidence=0.5, min_tracking_confidence=0.5))

    # 카메라를 먼저 연다: 카메라 실패 시 로봇 토크가 켜진 채로 남지 않게
    cap = open_camera(resolve_camera(args.camera), args.width, args.height)
    robot = None
    if args.robot:
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
        # 이동 제한은 직접 함: LeRobot의 max_relative_target은 '현재 위치' 기준이라
        # P게인이 낮으면 목표가 현재 위치 근처에 묶여 팔이 중력/마찰을 못 이기고 멈춤
        robot = SO101Follower(SO101FollowerConfig(port=args.port, id=args.id))
        try:
            robot.connect(calibrate=False)
        except Exception:
            cap.release()
            raise
    human, smooth, cmd = {}, {}, {}
    armed, last_pose_t, t0 = False, 0.0, time.monotonic()
    calib_buf, frame_buf, calib_until = [], [], 0.0
    dbg, goal, actual, jump_count = {}, {}, {}, {}
    range_until, range_buf, hw_seen = 0.0, [], False
    history = []   # (t, {"target":..., "actual":...}) 그래프용
    log = None if args.no_log else CsvLog(HERE / "logs" / time.strftime("teleop_%Y%m%d_%H%M%S.csv"))
    fps_t, fps_n, fps = time.monotonic(), 0, 0.0
    print(__doc__)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("프레임 읽기 실패")
                break
            now = time.monotonic()
            ts = int((now - t0) * 1000)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            pres = pose.detect_for_video(mp_img, ts)
            hres = hands.detect_for_video(mp_img, ts)

            pose_img = hand_img = None
            status = "no person"
            if pres.pose_world_landmarks:
                pose_img = pres.pose_landmarks[0]
                pw = np.array([[p.x, p.y, p.z] for p in pres.pose_world_landmarks[0]])
                hi = pick_right_hand(hres, pose_img[R_WRIST])
                hw = None
                if hi is not None:
                    hand_img = hres.hand_landmarks[hi]
                    hw = np.array([[p.x, p.y, p.z] for p in hres.hand_world_landmarks[hi]])
                if calib_until:
                    frame_buf.append(body_frame(pw))
                # 등록 중에는 매 프레임 몸 방향으로 계산 (등록 끝나면 평균 몸 방향 고정)
                raw = human_angles(pw, hw, human, None if calib_until else body)
                dbg = {"raw": raw, "pose_world": {n: pw[i].round(3).tolist() for n, i in DBG_POINTS.items()},
                       "hand_world": hw.round(3).tolist() if hw is not None else None,
                       "hand_handedness": hres.handedness[hi][0].category_name if hi is not None else None}
                for k, v in raw.items():
                    if k in smooth and k in ANGULAR:
                        v = smooth[k] + wrap180(v - smooth[k])     # 각도 경계(±180) 넘을 때 튀지 않게
                    if k in smooth and k in ("wrist_flex", "wrist_roll"):
                        if abs(v - smooth[k]) > JUMP_LIMIT:        # 한 프레임 큰 점프 = 오검출 의심
                            jump_count[k] = jump_count.get(k, 0) + 1
                            if jump_count[k] < JUMP_CONFIRM:
                                continue                            # 이번 프레임 무시 (직전 값 유지)
                        jump_count[k] = 0
                    smooth[k] = v if k not in smooth else smooth[k] + EMA_ALPHA * (v - smooth[k])
                    if k in ANGULAR:
                        smooth[k] = wrap180(smooth[k])
                human = dict(smooth)
                last_pose_t = now
                hw_seen = hw is not None
                status = "tracking" + ("" if hw_seen else " (no hand)")

            # 기준 자세 등록: 1초 동안 평균
            if calib_until:
                if human and now - last_pose_t < POSE_LOST_TIMEOUT:
                    calib_buf.append(dict(human))
                status = f"calibrating... {calib_until - now:.1f}s"
                if now >= calib_until:
                    if calib_buf and frame_buf:
                        up = unit(np.mean([f[1] for f in frame_buf], axis=0))
                        left = np.mean([f[0] for f in frame_buf], axis=0)
                        left = unit(left - np.dot(left, up) * up)
                        body = (left, up, np.cross(left, up))
                        neutral = {j: float(np.mean([b[j] for b in calib_buf])) for j in ARM_JOINTS}
                        for j in ANGULAR:   # ±180 경계를 걸치면 원형 평균
                            r = np.radians([b[j] for b in calib_buf])
                            neutral[j] = float(np.degrees(np.arctan2(np.sin(r).mean(), np.cos(r).mean())))
                        ranges = {}   # 가동범위는 기준자세 대비 값이라 기준자세가 바뀌면 다시 기록
                        save_calib()
                        print("[calib] 저장:", {k: round(v, 1) for k, v in neutral.items()})
                        print("[calib] 이제 'r'로 가동범위를 기록하세요")
                    calib_until, calib_buf, frame_buf = 0.0, [], []

            # 가동범위 기록: RANGE_SECONDS 동안 사람 각도(기준자세 대비) 수집
            if range_until:
                if human and neutral and now - last_pose_t < POSE_LOST_TIMEOUT:
                    s = {j: human_delta(human, neutral, j) for j in ARM_JOINTS[:3]}
                    if hw_seen:   # 손이 보일 때만 손목/그리퍼 샘플
                        s.update({j: human_delta(human, neutral, j) for j in ("wrist_flex", "wrist_roll")})
                        s["gripper"] = human["gripper"]
                    range_buf.append(s)
                status = f"RANGE REC {range_until - now:4.1f}s - move every joint to both ends"
                if now >= range_until:
                    ranges, skipped = compute_ranges(range_buf)
                    save_calib()
                    print("[range] 저장:", {j: tuple(round(x, 1) for x in v) for j, v in ranges.items()})
                    if skipped:
                        print("[range] 범위가 부족해 배율(GAIN) 방식 유지:", skipped)
                    range_until, range_buf = 0.0, []

            tracking = now - last_pose_t < POSE_LOST_TIMEOUT
            if human and neutral:
                cmd = to_robot(human, neutral, limits, ranges)
                if robot and armed and tracking and not calib_until and not range_until:
                    # '직전 목표' 기준 속도 제한 -> 목표가 조금씩 전진하며 로봇이 따라옴
                    for j in JOINTS:
                        lim = args.max_step * (2.5 if j == "gripper" else 1.0)   # gripper는 0~100 단위
                        goal[j] += float(np.clip(cmd[j] - goal[j], -lim, lim))
                    robot.send_action({f"{j}.pos": v for j, v in goal.items()})

            draw(frame, pose_img, hand_img)
            view = cv2.flip(frame, 1)   # 거울 화면 (계산은 원본 기준)
            fps_n += 1
            if now - fps_t > 1:
                fps, fps_n, fps_t = fps_n / (now - fps_t), 0, now
            if robot:
                try:
                    obs = robot.get_observation()
                    actual = {j: float(obs[f"{j}.pos"]) for j in JOINTS}
                except Exception as e:   # 읽기 실패 한 번으로 텔레옵을 죽이지 않음
                    print("[robot] 위치 읽기 실패:", e)
            t_rel = now - t0
            history.append((t_rel, {"target": dict(cmd), "actual": dict(actual)}))
            while history and t_rel - history[0][0] > PLOT_SECONDS:
                history.pop(0)
            if log and human:
                human_rel = {j: (human[j] * 100 if j == "gripper" else wrap180(human[j] - neutral.get(j, 0.0))) for j in JOINTS}
                log.write(t_rel, armed, tracking, human_rel, cmd, goal if armed else {}, actual)
            draw_panel(view, human, neutral, cmd, armed, robot is not None, f"{status} | {fps:.0f}fps", actual)
            draw_plots(view, history, limits)
            cv2.imshow("SO-101 arm teleop", view)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("s"):
                DEBUG_DIR.mkdir(exist_ok=True)
                stem = DEBUG_DIR / time.strftime("snap_%H%M%S")
                cv2.imwrite(str(stem.with_suffix(".jpg")), view)
                stem.with_suffix(".json").write_text(json.dumps(
                    {"human": human, "neutral": neutral, "cmd": cmd, "goal": goal, "actual": actual,
                     "body_frame": [v.tolist() for v in body] if body else None, **dbg}, indent=1))
                print(f"[snap] {stem}.jpg/.json 저장")
            if key == ord("n"):
                armed, calib_until, calib_buf, frame_buf = False, now + 1.0, [], []
                print("[calib] 기준 자세 유지하세요 (1초)")
            if key == ord("r"):
                if not neutral:
                    print("먼저 'n'으로 기준 자세를 등록하세요")
                else:
                    armed, range_until, range_buf = False, now + RANGE_SECONDS, []
                    print(f"[range] {RANGE_SECONDS:.0f}초 동안 관절마다 양쪽 끝까지 움직이세요 (로봇 전송 정지됨)")
            if key == ord(" ") and robot:
                if not neutral:
                    print("먼저 'n'으로 기준 자세를 등록하세요")
                else:
                    armed = not armed
                    if armed:   # 현재 로봇 자세에서 출발
                        obs = robot.get_observation()
                        goal = {j: float(obs[f"{j}.pos"]) for j in JOINTS}
                        print("[robot] 전송 ON, 현재 로봇 자세:", {j: round(v, 1) for j, v in goal.items()})
                    else:
                        print("[robot] 전송 OFF")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        pose.close()
        hands.close()
        if log:
            log.close()
        if robot:
            robot.disconnect()


if __name__ == "__main__":
    main()
