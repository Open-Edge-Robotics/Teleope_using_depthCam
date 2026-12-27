# 설치 (Windows, Python 3.12)

`.venv`는 PC마다 새로 만든다. 경로가 venv 안에 박혀 있어서 다른 PC의 `.venv`를 복사하면 동작하지 않는다.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

`requirements.txt`는 개발 PC의 패키지 버전과 같다(lerobot 0.6.1, torch 2.11.0 CPU, mediapipe 1.0.1).

MediaPipe 모델 두 개를 `models/`에 받는다:

```powershell
mkdir models
curl.exe -L -o models/pose_landmarker_full.task https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task
curl.exe -L -o models/hand_landmarker.task https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
```

## 실행

```powershell
.\.venv\Scripts\python.exe body_teleop.py --robot    # RealSense, 몸 기준 (조정 없이 사용)
.\.venv\Scripts\python.exe rs_teleop.py --robot      # RealSense, 이전 방식
.\.venv\Scripts\python.exe ee_teleop.py --robot      # Osmo 웹캠
```

`body_teleop.py`:
- 카메라 앞에 앉아 오른손을 1초 가만히 들고 있으면 연결된다. 손을 내리거나 놓치면 로봇은 그 자리에 멈추고, 3초가 지나면 연결이 풀린다.
- 일시정지(PAUSED)나 연결 대기(IDLE) 중에는 로봇이 프로그램 시작 때 자세로 천천히 돌아간다. 다시 연결되면 그 자세에서 손 위치로 천천히 움직인다.
- 연결되는 순간에는 로봇이 지금 자세(시작 자세) 그대로 있고, 손을 움직이는 만큼 사람 팔 자세(절대 매핑)로 서서히 옮겨 간다. 손을 가만히 두면 로봇도 움직이지 않고, 보통 10초 정도 움직이면 절대 매핑이 된다.
- `--space-start`를 붙이면 일시정지 상태로 시작한다. SPACE를 누른 뒤 손을 1초 멈춰야 연결되고, 손을 3초 넘게 놓쳐 연결이 풀리면 다시 SPACE가 필요하다.
- 키는 SPACE(일시정지), q(종료), F11(전체 화면 <-> 창)이 있다. 화면은 전체 화면으로 시작하고 창 크기에 맞춰 자동으로 배치된다. `f`, `n`, `c`, `h`, `--ego`, `--camera-ref`, `hand_measure.py`는 필요 없다.
- 화면에 측정 상태가 표시된다: 팔 길이와 표본 수, 손과 카메라 사이 거리, 그리퍼 주먹/편 손 기준값.
- 손목 꺾임(4번): 기본은 손등(손목에서 손가락 뿌리까지)이 향한 위아래 각을 그리퍼가 그대로 따른다. 손가락만 굽히면 그리퍼는 움직이지 않고, 손 전체를 숙여야 따라 숙인다. `--wrist-rel`을 붙이면 팔뚝 대비 손목을 꺾은 만큼만 꺾인다. 화면의 `wrist:` 줄에서 확인한다.
- 로봇 손목 카메라: `--robot-cam 1`을 붙이면 화면 위에 탭(1 DEPTH CAM / 2 ROBOT CAM / 3 BOTH)이 생긴다. 탭을 클릭하거나 1/2/3 키로 바꾼다. 번호는 PC마다 다를 수 있다(개발 PC에서는 Innomaker U20CAM이 1번). 해상도는 `--robot-cam-size 1280x720`처럼 바꾼다. 화면 표시 전용이라 로봇 제어 속도에는 영향이 없다. 손목 카메라는 MJPG(압축)로 열고, DEPTH 탭에서는 닫는다. RealSense가 USB 2.x로 연결돼 있으면 손목 카메라가 비압축으로 열릴 때 RealSense 깊이가 끊겨 텔레옵이 멈추기 때문이다. 시작할 때 콘솔에 `[robot cam] ... (MJPG 640x480)`이 찍히는지 확인한다.
- 떨림: 로봇에 보내기 직전에 관절별 필터와 작은 데드밴드(팔 0.3도, 4번 1도, 5번 1.5도, 그리퍼 2도)를 거친다. 값은 `body_teleop.py`의 `CMD_MIN_CUTOFF`, `CMD_BETA`, `CMD_DEADBAND`, `STEP_MULT`에서 조정한다.
- 손목 회전(5번): 팔뚝이 수평이면 손바닥이 아래일 때 0, 팔뚝을 세우면(손을 들어 올림) 손바닥이 몸 앞을 볼 때 0이다. 거기서 90도 돌리면 그리퍼도 90도 돌아 옆으로 집는 자세가 된다. 화면의 `wrist turn: hand .. -> robot ..` 줄에서 확인한다.
- 오른쪽 패널의 미니맵(TOP: 위에서 본 그림, SIDE: 옆에서 본 그림)은 손 위치(점)가 로봇에서 어떤 동작인지 보여 준다. 방향선은 로봇 회전각(L30/R30), 동심원은 로봇이 뻗는 거리, 가로선은 로봇 손목 높이, 붉은 영역은 로봇이 갈 수 없는 곳이다. 하늘색 원은 로봇의 실제 손목 위치다.

## 평가

```powershell
.\.venv\Scripts\python.exe sim_eval.py 100           # SO-101 URDF 가상 시험 100회 -> sim_results.csv, sim_summary.json
.\.venv\Scripts\python.exe replay_eval.py            # recordings/의 실제 녹화 재생 -> replay_results.csv
```

- 로봇 포트 기본값은 `COM3`이다. 다르면 `--port COMx`로 지정한다.
- 로봇 캘리브레이션: `--id`를 생략하면 `~/.cache/huggingface/lerobot/calibration/robots/so_follower/`에서 자동으로 고른다. `my_follower.json`이 있으면 그 파일을 쓰고, 없으면 그 폴더에 하나뿐인 파일을 쓴다. 파일이 여러 개면 `--id 이름`으로 지정한다.
- `arm_calib.json`, `gripper_calib.json`, `rs_axes.json`은 사람과 카메라 배치에 따른 값이라 저장소에 넣지 않았다. 없으면 기본값으로 동작하고, 필요하면 각 스크립트에서 등록한다(`n`, `f` 키, `hand_measure.py`).
