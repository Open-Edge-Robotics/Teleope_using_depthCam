"""실제 녹화(recordings/rs_*: video.avi + depth_raw + data.csv)를 새 방식(body_teleop)으로 다시 돌려
녹화 당시 방식(rs_teleop, data.csv에 기록된 값)과 같은 프레임에서 비교. 로봇 없이 가상으로.

지표 (세션마다):
  track%      녹화 당시 연결된 프레임 중 손을 신뢰할 만하게 잰 비율 (지금: tracking, 새: 신뢰도 > 0.2)
  raw_jump    필터 전 손 위치가 한 프레임에 8cm 넘게 튄 횟수/분 (지금: 손바닥 점 중앙값, 새: 가장 가까운 깊이 무리)
  tgt_jump    로봇 손목점 목표가 한 프레임에 5cm 넘게 바뀐 횟수/분 (연결된 동안. 새 방식 속도 제한 0.6m/s = 16fps에서 3.7cm)
  tgt_p99     로봇 손목점 목표의 프레임당 이동 상위 1% (cm)
  새 방식만   : 자동 연결 시간 비율, 팔 길이, 손 크기 배율, 그리퍼 주먹/편 손 기준, 어깨 튐 거부 수
실행: python replay_eval.py [세션 이름 ...] [--workers 6]
"""
import argparse
import csv
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
J5 = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]


def read_csv(path):
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    num = lambda v: float(v) if v not in ("", None) else np.nan
    return {k: np.array([num(r[k]) for r in rows]) for k in rows[0]}


def wrist_points(kin, d, prefix):
    out = np.full((len(d["t"]), 3), np.nan)
    for i in range(len(d["t"])):
        q = {j: d[f"{prefix}_{j}"][i] for j in J5}
        if not any(np.isnan(v) for v in q.values()):
            out[i] = kin.fk(q, "wrist_flex")[:3, 3]
    return out


def jumps(P, t, mask, thr):
    """연속 프레임(0.2초 이내) 사이 이동이 thr 넘는 횟수/분, 이동 p99(cm)."""
    idx = np.where(mask)[0]
    if len(idx) < 10:
        return np.nan, np.nan
    d = np.linalg.norm(np.diff(P[idx], axis=0), axis=1)
    ok = (np.diff(t[idx]) < 0.2) & ~np.isnan(d)
    d = d[ok]
    minutes = max((t[idx[-1]] - t[idx[0]]) / 60, 1e-6)
    return float((d > thr).sum() / minutes), float(np.percentile(d, 99) * 100) if len(d) else np.nan


def run(session):
    import cv2
    import arm_teleop as at
    import body_teleop as bt
    import ee_teleop as ee
    from so101_kin import SO101Kinematics
    d_rec = HERE / "recordings" / session
    meta = json.loads((d_rec / "meta.json").read_text())
    ci = meta["color_intrinsics"]
    cam = bt.Depth3D(ci["fx"], ci["fy"], ci["ppx"], ci["ppy"], ci["width"], ci["height"])
    kin = SO101Kinematics()
    lim = at.load_robot_limits("my_follower")
    limits = {j: (-lim[j], lim[j]) for j in at.ARM_JOINTS}
    old = read_csv(d_rec / "data.csv")
    t = old["t"]
    tele = bt.BodyTeleop(cam, np.array(meta["up_cam"]), kin, limits, dict(ee.SIM_START))
    cap = cv2.VideoCapture(str(d_rec / "video.avi"))
    n = len(t)
    raw = np.full((n, 3), np.nan)
    tgt = np.full((n, 3), np.nan)
    q = np.zeros(n)
    state = np.zeros(n, int)
    tj = 0
    for i in range(n):
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)                         # 녹화 영상은 좌우 반전 저장
        dp = d_rec / "depth_raw" / f"{i:06d}.png"
        depth = cv2.imread(str(dp), cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000.0 if dp.exists() else None
        o = tele.step(frame, depth, float(t[i]))
        q[i] = o["q"]
        state[i] = {"IDLE": 0, "ACTIVE": 1, "HOLD": 2, "PAUSED": 3}[o["state"]]
        tj += int(bool(o.get("torso_jump")))
        if o.get("meas") is not None and o["q"] > 0:
            raw[i] = o["meas"]["palm"]
        if o.get("target") is not None and o["state"] == "ACTIVE":
            tgt[i] = o["target"]

    # 지금 방식: 기록된 손 위치(카메라 기준 또는 어깨 기준)와 목표 관절 -> 손목점
    old_raw = np.c_[old["x_px"], old["x_py"], old["x_pz"]]
    if "x_shx" in old and not np.all(np.isnan(old["x_shx"])):
        old_raw = old_raw + np.c_[old["x_shx"], old["x_shy"], old["x_shzf"]]   # 어깨 기준 기록이면 카메라 기준으로
    old_tgt = wrist_points(kin, old, "target")
    armed = old["armed"] == 1
    r = {"session": session, "frames": n, "minutes": round((t[-1] - t[0]) / 60, 2),
         "sh_dist": round(float(np.nanmedian(old["x_sh_z"])), 2)}
    r["old_track"] = round(float(np.nanmean(old["tracking"][armed])) * 100, 1) if armed.any() else np.nan
    r["new_track"] = round(float(np.mean(q[armed] > 0.2)) * 100, 1) if armed.any() else np.nan
    r["old_raw_jump"], _ = jumps(old_raw, t, ~np.isnan(old_raw[:, 2]), 0.08)
    r["new_raw_jump"], _ = jumps(raw, t, ~np.isnan(raw[:, 2]), 0.08)
    r["old_tgt_jump"], r["old_tgt_p99"] = jumps(old_tgt, t, armed & ~np.isnan(old_tgt[:, 0]), 0.05)
    r["new_tgt_jump"], r["new_tgt_p99"] = jumps(tgt, t, ~np.isnan(tgt[:, 0]), 0.05)
    r["new_active"] = round(float(np.mean(state == 1)) * 100, 1)
    r["new_hold"] = round(float(np.mean(state == 2)) * 100, 1)
    r["arm_len"] = round(tele.arm.value, 3)
    r["arm_samples"] = len(tele.arm.hist)
    r["hand_scale"] = np.nan
    r["grip_lo"], r["grip_hi"] = round(tele.grip.lo, 2), round(tele.grip.hi, 2)
    r["torso_rejects"] = tj
    for k, v in list(r.items()):
        if isinstance(v, float):
            r[k] = round(v, 2)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sessions", nargs="*")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    sessions = args.sessions or sorted(p.name for p in (HERE / "recordings").glob("rs_*")
                                       if (p / "depth_raw").is_dir() and (p / "video.avi").exists())
    if not sessions:
        sys.exit("recordings/ 에 녹화가 없습니다. 먼저 python rs_teleop.py --record 로 녹화하세요.")
    with Pool(args.workers) as pool:
        rows = []
        for r in pool.imap_unordered(run, sessions):
            rows.append(r)
            print(f"{r['session']}: track {r['old_track']}% -> {r['new_track']}% | raw jump/min {r['old_raw_jump']} -> "
                  f"{r['new_raw_jump']} | target jump/min {r['old_tgt_jump']} -> {r['new_tgt_jump']} | "
                  f"arm {r['arm_len']} scale {r['hand_scale']} grip {r['grip_lo']}-{r['grip_hi']}", flush=True)
    rows.sort(key=lambda r: r["session"])
    out = HERE / "replay_results.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("결과:", out)


if __name__ == "__main__":
    sys.exit(main())
