"""그리퍼 판정용 손 측정: 다섯 손가락 값을 동작별로 재서 임계값을 정하고 gripper_calib.json에 저장.

실행 (arm_teleop.py 등 카메라 쓰는 프로그램은 먼저 종료):
  python hand_measure.py
화면 안내에 따라 오른손으로 4가지 동작을 각 4초씩 유지:
  OPEN  손 쫙 펴기 / PINCH 엄지-검지 붙이기(나머지 손가락은 편 채로)
  HALF  엄지-검지 반쯤 벌리기 / FIST 주먹
"""
import json
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

HERE = Path(__file__).parent
OUT_PATH = HERE / "gripper_calib.json"
PHASES = [("OPEN", "Open hand wide (all fingers spread)"),
          ("PINCH", "Touch thumb tip to index tip (others open)"),
          ("HALF", "Thumb-index half open"),
          ("FIST", "Make a fist")]
PHASE_SECONDS, SETTLE_SECONDS = 4.0, 1.0   # 동작 바꾸는 첫 1초는 버림
FINGERS = {"index": (5, 8), "middle": (9, 12), "ring": (13, 16), "pinky": (17, 20)}


def hand_metrics(hw):
    """hw: hand world (21,3). 거리 비율이라 손 크기/거리/거울상 판정과 무관."""
    d = lambda a, b: float(np.linalg.norm(hw[a] - hw[b]))
    size = d(0, 9) + 1e-9
    m = {"pinch": d(4, 8) / size}
    for name, (mcp, tip) in FINGERS.items():
        m[name] = d(0, tip) / (d(0, mcp) + 1e-9)          # 손끝까지 / 뿌리까지: 주먹 ~1, 폄 ~2
    m["thumb"] = d(4, 17) / size                            # 엄지 끝 <-> 새끼 뿌리: 엄지 접으면 작아짐
    m["openness"] = float(np.mean([m[f] for f in FINGERS]))
    return m


def main():
    from find_osmo import find_osmo
    found = find_osmo()
    idx = found[0] if found else 0
    cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    if not (cap.isOpened() and cap.read()[0]):
        raise RuntimeError("카메라 열기 실패: arm_teleop.py 등 카메라 쓰는 프로그램을 먼저 종료하세요")
    hands = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(HERE / "models/hand_landmarker.task")),
        running_mode=vision.RunningMode.VIDEO, num_hands=1))

    data = {p: [] for p, _ in PHASES}
    t0 = time.monotonic()
    total = len(PHASES) * PHASE_SECONDS + 3.0   # 시작 전 3초 준비
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        now = time.monotonic() - t0
        if now > total:
            break
        res = hands.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,
                                              data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), int(now * 1000))
        view = cv2.flip(frame, 1)
        if now < 3.0:
            msg, sub = f"Get ready... {3 - now:.1f}", "Right hand in view"
        else:
            i = int((now - 3.0) // PHASE_SECONDS)
            name, sub = PHASES[i]
            t_in = (now - 3.0) - i * PHASE_SECONDS
            msg = f"{i + 1}/{len(PHASES)} {name}  {PHASE_SECONDS - t_in:.1f}s"
            if res.hand_world_landmarks and t_in > SETTLE_SECONDS:
                hw = np.array([[p.x, p.y, p.z] for p in res.hand_world_landmarks[0]])
                data[name].append(hand_metrics(hw))
        if res.hand_landmarks:
            h, w = view.shape[:2]
            for c in vision.HandLandmarksConnections.HAND_CONNECTIONS:
                a, b = res.hand_landmarks[0][c.start], res.hand_landmarks[0][c.end]
                cv2.line(view, (int((1 - a.x) * w), int(a.y * h)), (int((1 - b.x) * w), int(b.y * h)), (255, 200, 0), 2)
        cv2.putText(view, msg, (30, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 255, 255), 4)
        cv2.putText(view, sub, (30, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        cv2.imshow("hand measure", view)
        if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
            return
    cap.release()
    cv2.destroyAllWindows()
    hands.close()

    keys = ["pinch", "openness", "index", "middle", "ring", "pinky", "thumb"]
    print(f"\n{'phase':<6}{'n':>4} " + " ".join(f"{k:>16}" for k in keys))
    stats = {}
    for p, _ in PHASES:
        rows = data[p]
        if not rows:
            print(f"{p:<6}   0  (손 인식 안 됨)")
            continue
        stats[p] = {k: np.percentile([r[k] for r in rows], [5, 50, 95]) for k in keys}
        print(f"{p:<6}{len(rows):>4} " + " ".join(f"{s[0]:4.2f}/{s[1]:4.2f}/{s[2]:4.2f}"[:16].rjust(16)
                                                for s in (stats[p][k] for k in keys)))
    print("(각 칸: 5% / 중앙값 / 95%)")

    if not all(p in stats for p in ("OPEN", "PINCH", "FIST")):
        print("OPEN/PINCH/FIST 중 인식 안 된 동작이 있어 임계값을 저장하지 않았습니다.")
        return
    pinch_touch = stats["PINCH"]["pinch"][2]          # 붙였을 때 가장 크게 나온 값
    pinch_open = stats["OPEN"]["pinch"][0]            # 폈을 때 가장 작게 나온 값
    gap = pinch_open - pinch_touch
    fist_open = stats["FIST"]["openness"][2]
    open_open = stats["OPEN"]["openness"][0]
    calib = {
        # 붙임 상한보다 조금 위까지는 0으로 고정(닿아 있을 때 흔들림 제거), 폄 하한보다 조금 아래부터 100
        "pinch_close": float(pinch_touch + 0.15 * gap),
        "pinch_open": float(pinch_open - 0.10 * gap),
        # 주먹 판정: 네 손가락 평균 펴짐이 이보다 작으면 무조건 닫힘
        "fist_openness": float(fist_open + 0.3 * (open_open - fist_open)),
        "measured": {p: {k: [round(float(x), 3) for x in v] for k, v in s.items()} for p, s in stats.items()},
    }
    if gap <= 0.05:
        print(f"\n[경고] 붙임({pinch_touch:.2f})과 폄({pinch_open:.2f})이 잘 구분되지 않습니다. 손이 화면에 크게 보이게 다시 측정하세요.")
    OUT_PATH.write_text(json.dumps(calib, indent=2))
    print(f"\n임계값 저장 -> {OUT_PATH.name}")
    print(f"  pinch <= {calib['pinch_close']:.2f}  : 그리퍼 0 (닫힘)")
    print(f"  pinch >= {calib['pinch_open']:.2f}  : 그리퍼 100 (열림)")
    print(f"  openness < {calib['fist_openness']:.2f} : 주먹 -> 그리퍼 0")


if __name__ == "__main__":
    main()
