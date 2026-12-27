"""SO-101 정기구학(FK) / 역기구학(IK). URDF(TheRobotStudio so101_new_calib.urdf)를 직접 읽음.

각도 단위는 LeRobot과 동일한 '도'(0 = 캘리브레이션 범위 중간). URDF 관절값(rad) = radians(LeRobot 도).
(LeRobot RobotKinematics도 같은 URDF에 deg2rad만 해서 넣음.)
Windows에는 placo 휠이 없어 scipy least_squares로 IK를 푼다.
"""
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

URDF_PATH = Path(__file__).parent / "urdf" / "so101_new_calib.urdf"
CHAIN = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper_frame_joint"]
IK_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex"]   # 끝단 위치를 맞추는 관절 (손목은 손에서 직접)


def _origin_tf(el):
    o = el.find("origin")
    xyz = np.array([float(v) for v in o.get("xyz", "0 0 0").split()]) if o is not None else np.zeros(3)
    rpy = [float(v) for v in o.get("rpy", "0 0 0").split()] if o is not None else [0, 0, 0]
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()   # URDF rpy = 고정축 x,y,z
    T[:3, 3] = xyz
    return T


def _wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def pitch_roll(d, n, up=np.array([0.0, 0.0, 1.0])):
    """가리키는 방향 d, 옆 방향 n (같은 좌표계, up = 위) -> (pitch, roll) 도.
    pitch: d가 수평에서 위로 든 각. roll: d 축 기준으로 n이 '위 방향(d에 수직 성분)'에서 돌아간 각.
    사람 손과 로봇 그리퍼에 같은 함수를 써서 부호 규약이 자동으로 일치."""
    pitch = np.degrees(np.arctan2(d[2], np.hypot(d[0], d[1])))
    ref = up - np.dot(up, d) * d
    if np.linalg.norm(ref) < 0.2:          # 거의 수직으로 가리키면 앞(x) 방향을 기준으로
        ref = np.array([1.0, 0, 0]) - d[0] * d
    ref /= np.linalg.norm(ref)
    roll = np.degrees(np.arctan2(np.dot(np.cross(ref, n), d), np.dot(ref, n)))
    return float(pitch), float(roll)


class SO101Kinematics:
    def __init__(self, urdf_path=URDF_PATH):
        root = ET.parse(urdf_path).getroot()
        joints = {j.get("name"): j for j in root.findall("joint")}
        self.joints = []
        for name in CHAIN:
            j = joints[name]
            axis = j.find("axis")
            lim = j.find("limit")
            self.joints.append({
                "name": name,
                "T": _origin_tf(j),
                "axis": np.array([float(v) for v in axis.get("xyz").split()]) if axis is not None else np.zeros(3),
                "revolute": j.get("type") == "revolute",
                "limit_deg": (np.degrees(float(lim.get("lower"))), np.degrees(float(lim.get("upper"))))
                if lim is not None else None,
            })
        # 집게(움직이는 턱) 관절: gripper_link 기준 원점/회전축 -> 집게가 닫히는 방향 계산용
        gj = joints["gripper"]
        self._jaw_R = _origin_tf(gj)[:3, :3]
        self._jaw_axis = np.array([float(v) for v in gj.find("axis").get("xyz").split()])

    def gripper_close_dir(self, q_deg):
        """그리퍼가 가리키는 방향 d와, 집게가 닫히는 방향 c (base 기준 단위벡터, c ⟂ d).
        c = (집게 회전축) x d. wrist_roll 0에서 c는 위아래(상하로 닫힘) - URDF 확인."""
        d, _ = self.gripper_axes(q_deg)
        T_gl = self.fk(q_deg, "gripper_frame_joint")          # gripper_link 프레임
        axis = T_gl[:3, :3] @ self._jaw_R @ self._jaw_axis
        c = np.cross(axis, d)
        return d, c / np.linalg.norm(c)

    def fk(self, q_deg, until=None):
        """q_deg: {관절명: 도}. 반환: 그리퍼 끝(gripper_frame_link) 4x4 (base_link 기준, m).
        until='wrist_flex' 처럼 주면 그 관절 위치(회전 전)에서 멈춤 -> 손목 점."""
        T = np.eye(4)
        for j in self.joints:
            T = T @ j["T"]
            if j["name"] == until:
                return T
            if j["revolute"]:
                R = np.eye(4)
                R[:3, :3] = Rotation.from_rotvec(j["axis"] * np.radians(q_deg.get(j["name"], 0.0))).as_matrix()
                T = T @ R
        return T

    def gripper_axes(self, q_deg):
        """그리퍼가 가리키는 방향 d(손목 롤 축 -> 그리퍼 끝)와 그에 수직인 그리퍼 옆 방향 n (base 기준 단위벡터)."""
        T_tip = self.fk(q_deg)
        d = T_tip[:3, 3] - self.fk(q_deg, "wrist_roll")[:3, 3]
        d /= np.linalg.norm(d)
        if not hasattr(self, "_side_col"):   # 그리퍼 프레임 축 중 가리키는 방향과 가장 수직인 축 하나를 옆 방향으로
            self._side_col = int(np.argmin([abs(np.dot(T_tip[:3, i], d)) for i in range(3)]))
        n = T_tip[:3, self._side_col]
        n = n - np.dot(n, d) * d
        return d, n / np.linalg.norm(n)

    def gripper_pitch_roll(self, q_deg):
        return pitch_roll(*self.gripper_axes(q_deg))

    def solve_wrist(self, q_deg, pitch_des, roll_des, limits_deg, iters=3):
        """2,3,4번 축이 평행 -> 그리퍼 pitch는 wrist_flex에, roll은 wrist_roll에 거의 선형.
        기울기를 수치로 구해 뉴턴 반복 (부호를 가정하지 않음). roll_des=None이면 wrist_roll은 그대로."""
        q = dict(q_deg)
        for _ in range(iters):
            p0, r0 = self.gripper_pitch_roll(q)
            sp = self.gripper_pitch_roll(dict(q, wrist_flex=q["wrist_flex"] + 1.0))[0] - p0
            sr = _wrap(self.gripper_pitch_roll(dict(q, wrist_roll=q["wrist_roll"] + 1.0))[1] - r0)
            if abs(sp) > 0.2:
                q["wrist_flex"] = float(np.clip(q["wrist_flex"] + (pitch_des - p0) / sp, *limits_deg["wrist_flex"]))
            if roll_des is not None and abs(sr) > 0.2:
                q["wrist_roll"] = float(np.clip(q["wrist_roll"] + _wrap(roll_des - r0) / sr, *limits_deg["wrist_roll"]))
        return q

    def roll_sign(self, q_deg):
        """wrist_roll +1도가 그리퍼를 '가리키는 축 기준 오른손 방향'으로 몇 도 돌리는지 (URDF상 약 -1)."""
        d0, n0 = self.gripper_axes(q_deg)
        _, n1 = self.gripper_axes(dict(q_deg, wrist_roll=q_deg["wrist_roll"] + 1.0))
        return float(np.degrees(np.arctan2(np.dot(np.cross(n0, n1), d0), np.dot(n0, n1))))

    def ik_position(self, target_xyz, q_deg, limits_deg, point=None, elbow_z=None, elbow_w=0.0, reg=1e-4):
        """IK_JOINTS만 움직여 point(None=그리퍼 끝, 'wrist_flex'=손목 점) 위치를 target에 맞춤.
        손목 점을 쓰면 손목 각도와 무관 -> 손목을 꺾어도 팔이 따라 움직이지 않음.
        elbow_z(m)를 주면 팔꿈치 관절 높이도 그 값에 가깝게 (가중치 elbow_w, 손목 위치와 절충).
        limits_deg: {관절: (lo, hi)} 로봇 캘리브레이션 한계. 반환: (새 q_deg, 위치 오차 m)."""
        x0 = np.array([q_deg[j] for j in IK_JOINTS])
        lo = np.array([limits_deg[j][0] for j in IK_JOINTS])
        hi = np.array([limits_deg[j][1] for j in IK_JOINTS])
        x0 = np.clip(x0, lo + 1e-3, hi - 1e-3)
        use_elbow = elbow_z is not None and elbow_w > 0

        def resid(x):
            q = dict(q_deg, **dict(zip(IK_JOINTS, x)))
            # 위치 오차(m) + 현재 자세에서 멀어지지 않게 아주 약한 정규화 (해가 여러 개일 때 튐 방지)
            r = [self.fk(q, point)[:3, 3] - target_xyz]
            if use_elbow:
                r.append([elbow_w * (self.fk(q, "elbow_flex")[2, 3] - elbow_z)])
            r.append(reg * (x - x0))
            return np.concatenate(r)

        sol = least_squares(resid, x0, bounds=(lo, hi), xtol=1e-6, ftol=1e-8, max_nfev=80 if use_elbow else 60)
        q = dict(q_deg, **dict(zip(IK_JOINTS, sol.x)))
        return q, float(np.linalg.norm(self.fk(q, point)[:3, 3] - target_xyz))
