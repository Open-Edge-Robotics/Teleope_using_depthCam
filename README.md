# SO-101 뎁스카메라 원격조종

RGB-D 카메라(Intel RealSense D435i) 한 대로 사람의 오른팔과 손을 측정해 **SO-101 팔로워 로봇(모터 6개)** 을 움직입니다.
리더암이나 장갑 없이 카메라 앞에서 팔을 움직이면 로봇이 따라옵니다.

## 특징
- **몸 기준 절대 매핑**: 손 위치를 어깨 기준으로 재고 팔 길이로 나눠 로봇 손목점 목표로 바꿉니다. 사람의 키나 앉은 자리가 달라도 따로 보정할 필요가 없습니다.
- **자동 측정**: 팔 길이와 그리퍼 기준값(주먹/편 손)을 실행 중에 자동으로 잡습니다.
- **자동 연결**: 오른손을 1초 가만히 들면 연결되고, 손을 놓치면 로봇이 그 자리에 멈춥니다. 3초가 지나면 연결이 풀립니다.
- **깊이 활용**: MediaPipe로 찾은 손 21점의 깊이 중 가장 가까운 무리를 손까지 거리로 씁니다. 그래서 뒤쪽 배경이나 몸의 깊이가 섞이지 않습니다. 손 3D 위치는 칼만 필터로, 관절 명령은 One Euro 필터와 데드밴드로 떨림을 줄입니다.
- **화면**: 관절별 목표/실제 그래프와 미니맵(위에서 본 그림, 옆에서 본 그림)으로 로봇이 갈 수 있는 범위를 보여 줍니다.

## 준비물
- SO-101 팔로워 로봇 ([lerobot](https://github.com/huggingface/lerobot)으로 캘리브레이션한 상태)
- Intel RealSense D435i (USB 3 권장)
- Windows, Python 3.12

## 빠른 시작
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
# MediaPipe 모델 받기: SETUP.md 참고
.\.venv\Scripts\python.exe body_teleop.py            # 가상 로봇으로 미리보기
.\.venv\Scripts\python.exe body_teleop.py --robot    # 실제 로봇 (기본 COM3, --port COMx)
```
키: SPACE = 일시정지/재개, q/ESC = 종료, F11 = 전체 화면 전환

자세한 설치와 옵션은 [SETUP.md](SETUP.md)에 있습니다.

## 파일
| 파일 | 역할 |
|---|---|
| `body_teleop.py` | **메인**: RealSense, 몸 기준 절대 매핑, 자동 연결 |
| `rs_teleop.py` | 이전 RealSense 방식. body_teleop가 손목 회전과 그리퍼 함수를 가져다 씁니다 |
| `ee_teleop.py` | 웹캠 손목점 IK 방식. body_teleop가 손목 관련 함수를 가져다 씁니다 |
| `arm_teleop.py` | 첫 방식(관절 각 직접 대응). 로봇 연결, 관절 한계, 그리기, 기록 같은 공통 함수 |
| `so101_kin.py` | SO-101 정·역기구학 (URDF를 직접 읽음) |
| `rs_cam.py` | RealSense 열기, 깊이 정렬, 가속도계로 '위' 방향 |
| `hand_measure.py`, `find_osmo.py` | 손 측정값, 웹캠 찾기 |
| `sim_eval.py` | SO-101 URDF 가상 시험 (사람 체형·자리·동작 무작위) |
| `replay_eval.py` | 직접 녹화한 영상(`recordings/`)을 새 방식으로 다시 돌려 평가 |

## 문서
- [docs/01_body_teleop_flow.md](docs/01_body_teleop_flow.md): 코드 흐름 (카메라 → 측정 → 매핑 → IK → 손목 → 필터 → 모터)
- [docs/02_run_tools.md](docs/02_run_tools.md): 실행 옵션, 평가 도구, 기록 형식

## 사용한 외부 자료
- SO-101 URDF (`urdf/so101_new_calib.urdf`): [TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100)
- [lerobot](https://github.com/huggingface/lerobot): 로봇 제어
- [MediaPipe](https://github.com/google-ai-edge/mediapipe): Pose / Hand Landmarker
