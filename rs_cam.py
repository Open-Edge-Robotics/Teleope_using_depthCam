"""Intel RealSense (D435i) 컬러 + 정렬된 깊이 + 픽셀 -> 3D(m) 변환.

USB 3이면 컬러/깊이 848x480, USB 2면 컬러 640x480 + 깊이 480x270 (모두 30fps).
실측 (USB 2.1): 컬러 640x480 + 깊이 640x480 @30은 시작은 되지만 깊이가 초당 0.4장만 갱신됨
 -> 같은 깊이 프레임을 최대 14초 재사용해서 손이 움직여도 옛 장면(손 뒤 벽 140cm)을 읽었음.
    깊이를 480x270으로 낮추면 컬러/깊이 모두 30fps, 시간차 2ms.
그래서 시작할 때 깊이가 실제로 갱신되는지 확인하고, 실행 중에도 컬러와 시간이 안 맞는 깊이는 버림.
깊이는 컬러 화면에 맞춰 정렬(align)해서, 컬러에서 찾은 손 랜드마크 픽셀의 깊이를 바로 읽을 수 있음.
"""
import time

import numpy as np
import pyrealsense2 as rs

# (컬러 w, h, 깊이 w, h, fps): 위에서부터 시도
MODES = [(848, 480, 848, 480, 30), (640, 480, 480, 270, 30), (640, 480, 640, 480, 15)]
STALE_MS = 100.0     # 컬러와 깊이 프레임 시각 차가 이보다 크면 깊이가 멈춘 것 -> 그 프레임은 깊이 없음


def gravity_up(n=40, timeout_ms=3000):
    """D435i 가속도계로 잰 '위' 방향 (카메라 좌표 단위벡터: x 오른쪽, y 아래, z 앞). 가속도계가 없거나
    (D435 등) 읽기 실패/카메라가 움직이는 중이면 None. 카메라를 숙이거나 들어 놓아도 손 높이와 앞뒤가 안 섞이게."""
    if not len(rs.context().query_devices()):      # 카메라 없으면 바로 (pipeline.start는 15초 기다림)
        return None
    pipe, cfg = rs.pipeline(), rs.config()
    cfg.enable_stream(rs.stream.accel)
    try:
        pipe.start(cfg)
    except Exception:
        return None
    acc = []
    try:
        for _ in range(n):
            m = pipe.wait_for_frames(timeout_ms).first_or_default(rs.stream.accel)
            if m:
                d = m.as_motion_frame().get_motion_data()
                acc.append((d.x, d.y, d.z))
    except Exception:
        return None
    finally:
        pipe.stop()
    if len(acc) < n // 2:
        return None
    a = np.array(acc[5:])
    g = a.mean(axis=0)
    if not 8.0 < np.linalg.norm(g) < 11.5 or a.std(axis=0).max() > 0.5:   # 흔들리는 중
        return None
    up = g / np.linalg.norm(g)
    return up if up[1] < 0 else -up      # 카메라를 뒤집어 달지 않는 한 위는 카메라 -y 쪽


def gravity_up_isolated(timeout_s=20):
    """gravity_up을 별도 프로세스에서 실행해 결과만 받음. 실패/타임아웃/프로세스가 죽으면 None.
    MediaPipe를 먼저 띄운 프로세스에서 가속도계(Windows HID 센서)를 열면 access violation이 나고 이어지는
    카메라 시작에서 프로그램이 죽음 (3/3 재현, MediaPipe 없이는 정상) -> 본 프로세스에서는 가속도계를 안 엶."""
    import json
    import subprocess
    import sys
    from pathlib import Path
    code = ("import json, rs_cam; u = rs_cam.gravity_up(); "
            "print('UP=' + json.dumps(None if u is None else [float(x) for x in u]))")
    try:
        out = subprocess.run([sys.executable, "-c", code], cwd=str(Path(__file__).parent),
                             capture_output=True, text=True, timeout=timeout_s).stdout
    except Exception:
        return None
    for line in reversed(out.splitlines()):
        if line.startswith("UP="):
            v = json.loads(line[3:])
            return None if v is None else np.array(v)
    return None


class RSCamera:
    def __init__(self, retries=1, imu=True):
        """시작 후 프레임이 안 들어오면(USB 재연결 직후 등 실측) 하드웨어 리셋 후 다시 시작.
        imu=True면 시작 전에 별도 프로세스로 가속도계를 읽어 실제 '위' 방향(self.up)을 구함."""
        self.n_read = self.n_stale = 0
        self.up = gravity_up_isolated() if imu else None
        if imu:
            time.sleep(0.5)              # 가속도계를 놓은 직후 바로 다시 열지 않게
        self.tilt = float(np.degrees(np.arccos(np.clip(-self.up[1], -1, 1)))) if self.up is not None else 0.0
        if self.up is not None and self.tilt > 40:   # 이렇게 기울여 둘 일은 거의 없음 -> 값이 잘못 읽힌 것으로 봄
            print(f"[realsense] 가속도계 기울기 {self.tilt:.0f}도는 비정상 -> 무시")
            self.up, self.tilt = None, 0.0
        if self.up is not None:
            print(f"[realsense] 가속도계: 카메라 기울기 {self.tilt:.1f}도 -> 실제 위 방향으로 보정")
        elif imu:
            print("[realsense] 가속도계 못 읽음 -> 카메라 위(-y)를 위로 사용 (카메라를 수평으로 두세요)")
        else:
            print("[realsense] 가속도계 안 씀 -> 카메라 위(-y)를 위로 사용 (카메라를 수평으로 두세요)")
        for attempt in range(retries + 1):
            if self._start():
                return
            print("[realsense] 프레임이 안 들어옴 -> 카메라 리셋 후 재시작")
            devs = rs.context().query_devices()
            if len(devs):
                devs[0].hardware_reset()
            for _ in range(20):          # 다시 잡힐 때까지 대기 (실측 약 2초)
                time.sleep(1)
                if len(rs.context().query_devices()):
                    break
            time.sleep(2)
        raise RuntimeError("RealSense에서 프레임을 받지 못했습니다. 케이블을 다시 꽂아 보세요.")

    def _start(self):
        """MODES를 차례로 시작해 보고, 깊이가 컬러만큼 갱신되는 첫 모드를 씀. 다 안 되면 False."""
        self.pipe = None
        for cw, ch, dw, dh, fps in MODES:
            pipe, cfg = rs.pipeline(), rs.config()
            cfg.enable_stream(rs.stream.color, cw, ch, rs.format.bgr8, fps)
            cfg.enable_stream(rs.stream.depth, dw, dh, rs.format.z16, fps)
            try:
                prof = pipe.start(cfg)
            except Exception:           # USB 2 등 대역폭 부족이면 다음 해상도
                continue
            rate = self._depth_rate(pipe)
            dev = prof.get_device()
            usb = dev.get_info(rs.camera_info.usb_type_descriptor) if dev.supports(rs.camera_info.usb_type_descriptor) else "?"
            if rate < 0.6:
                print(f"[realsense] color {cw}x{ch} + depth {dw}x{dh} @{fps}: 깊이 갱신 {rate * 100:.0f}% -> 다음 모드")
                pipe.stop()
                continue
            self.pipe, self.mode = pipe, (cw, ch, dw, dh, fps)
            self.align = rs.align(rs.stream.color)
            self.scale = dev.first_depth_sensor().get_depth_scale()
            self.intr = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
            print(f"[realsense] {dev.get_info(rs.camera_info.name)} USB {usb}: color {cw}x{ch}, depth {dw}x{dh} @{fps}")
            return True
        return False

    @staticmethod
    def _depth_rate(pipe, n=20):
        """새 깊이 프레임 수 / 새 컬러 프레임 수 (0~1). 프레임이 안 오면 0."""
        cn, dn = set(), set()
        try:
            for _ in range(n):
                fs = pipe.wait_for_frames(3000)
                c, d = fs.get_color_frame(), fs.get_depth_frame()
                if c:
                    cn.add(c.get_frame_number())
                if d:
                    dn.add(d.get_frame_number())
        except Exception:
            return 0.0
        return len(dn) / max(len(cn), 1)

    def read(self, timeout_ms=2000):
        """(ok, color BGR uint8, depth m float32 (컬러에 정렬) 또는 None = 이 프레임은 깊이가 멈춤/없음)."""
        try:
            fs = self.align.process(self.pipe.wait_for_frames(timeout_ms))
        except Exception:
            return False, None, None
        c, d = fs.get_color_frame(), fs.get_depth_frame()
        if not c:
            return False, None, None
        color = np.asanyarray(c.get_data())
        self.n_read += 1
        if not d or abs(c.get_timestamp() - d.get_timestamp()) > STALE_MS:
            self.n_stale += 1
            return True, color, None
        return True, color, np.asanyarray(d.get_data()).astype(np.float32) * self.scale

    def deproject(self, u, v, z):
        """픽셀 (u, v) + 깊이 z(m) -> 카메라 좌표 3D (m): x 오른쪽, y 아래, z 앞(카메라에서 멀어짐)."""
        return np.array(rs.rs2_deproject_pixel_to_point(self.intr, [float(u), float(v)], float(z)))

    def point(self, depth, u, v, win=3, q=30):
        """(u, v) 주변 (2*win+1)^2 픽셀의 유효 깊이 중 앞쪽(q 백분위)으로 3D 점. 깊이 없으면 None.
        손 가장자리 점은 창 안에 손 뒤 배경이 섞이므로 중앙값 대신 앞쪽 값을 씀."""
        h, w = depth.shape
        ui, vi = int(round(u)), int(round(v))
        if not (0 <= ui < w and 0 <= vi < h):
            return None
        patch = depth[max(vi - win, 0):vi + win + 1, max(ui - win, 0):ui + win + 1]
        valid = patch[(patch > 0.15) & (patch < 3.0)]
        if valid.size < 3:
            return None
        return self.deproject(u, v, float(np.percentile(valid, q)))

    def stop(self):
        if self.pipe:
            self.pipe.stop()
            self.pipe = None
