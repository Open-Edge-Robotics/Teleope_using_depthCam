"""DJI Osmo Action 웹캠을 이름으로 찾아 OpenCV 인덱스를 알려주고 미리보기를 띄운다.

Osmo 쪽 준비: USB-C 데이터 케이블 연결 -> 카메라 화면에서 USB 모드 'Webcam' 선택.

실행:
  python find_osmo.py            # Osmo가 연결될 때까지 기다렸다가 미리보기
  python find_osmo.py --list     # 카메라 목록만 출력
키: q / ESC 종료
"""
import argparse
import time

import cv2
from pygrabber.dshow_graph import FilterGraph

OSMO_KEYWORDS = ("osmo", "dji", "action")
VIRTUAL_KEYWORDS = ("obs", "virtual", "logi capture", "snap camera", "camo")


def list_cameras():
    """DirectShow 장치 이름 순서 == cv2.CAP_DSHOW 인덱스 순서."""
    return list(enumerate(n.strip() for n in FilterGraph().get_input_devices()))


def find_osmo():
    for idx, name in list_cameras():
        if any(k in name.lower() for k in OSMO_KEYWORDS):
            return idx, name
    return None


def preview(idx, name, width, height, fps):
    cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))  # 1080p30은 MJPG여야 대역폭이 나옴
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    if not cap.isOpened():
        raise RuntimeError(f"{name} (index {idx}) 를 열 수 없습니다. 다른 앱(DJI Mimo, OBS 등)이 쓰고 있는지 확인하세요.")
    t0, n = time.time(), 0
    while True:
        ok, frame = cap.read()
        if not ok:
            print("프레임 읽기 실패 (케이블/모드 확인)")
            break
        n += 1
        real_fps = n / (time.time() - t0)
        cv2.putText(frame, f"{name} idx={idx} {frame.shape[1]}x{frame.shape[0]} {real_fps:.1f}fps",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imshow("Osmo preview", frame)
        if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
            break
    print(f"\n해상도 {frame.shape[1]}x{frame.shape[0]}, 실측 {real_fps:.1f} fps")
    cap.release()
    cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--wait", type=float, default=120, help="Osmo 연결 대기 시간(초)")
    args = ap.parse_args()

    for idx, name in list_cameras():
        tag = " (가상 카메라)" if any(k in name.lower() for k in VIRTUAL_KEYWORDS) else ""
        print(f"  [{idx}] {name}{tag}")
    if args.list:
        return

    found, deadline = find_osmo(), time.time() + args.wait
    if not found:
        print("\nOsmo가 안 보입니다. USB-C 연결 후 카메라에서 'Webcam' 모드를 선택하세요. 기다리는 중...")
    while not found and time.time() < deadline:
        time.sleep(1)
        found = find_osmo()
    if not found:
        print("시간 초과: Osmo 웹캠을 찾지 못했습니다.")
        return

    idx, name = found
    print(f"\nOsmo 발견: index={idx}, name='{name}'")
    print("LeRobot 카메라 설정 예:")
    print(f"  osmo: {{type: opencv, index_or_path: {idx}, width: {args.width}, height: {args.height}, fps: {args.fps}}}")
    preview(idx, name, args.width, args.height, args.fps)


if __name__ == "__main__":
    main()
