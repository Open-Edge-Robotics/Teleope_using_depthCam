"""SO-101 URDF 가상 시험: 사람/자리/동작을 바꿔 가며 N회, 지금 방식(rs_teleop) vs 새 방식(body_teleop) 비교.

시험마다 무작위:
  사람  : 위팔 0.24~0.36m, 아래팔+손 0.27~0.40m, 어깨 폭 0.32~0.44m, 주먹/편 손 펴짐값(사람마다 다름)
  자리  : 카메라-어깨 거리 0.7~1.5m, 좌우/높이 어긋남, 몸 방향 ±30도, 카메라 숙임 0~15도
  동작  : 20초, 어깨 들기/좌우·팔꿈치 굽힘을 천천히 바꾸고 2~6초마다 쥐었다 폈다
  측정 오차: 깊이 잡음(거리 제곱에 비례), 손을 쥘 때 손바닥 깊이가 배경을 읽는 튐(먼 거리일수록 자주),
            손/아래팔이 어깨 앞을 지날 때 어깨 깊이가 손을 읽는 가림
새 방식의 손 측정(HandFit)은 MediaPipe가 필요해 여기서는 모델로 대신함: 튐의 85%는 "가장 가까운 무리" 선택이 버리고(신뢰도 낮춤),
15%는 절반 크기 오차가 남는다고 가정. 실제 손 측정 성능은 replay_eval.py(실제 녹화)로 따로 잼.

지표 (시험마다, 로봇 손목점 목표 기준, URDF IK):
  INV  자리/사람 불변성: 같은 관절 동작을 기준 사람(팔 0.6m, 1.0m 정면, 기울기 0)이 했을 때와 목표 차이(cm, 잡음 없음)
  ROB  측정 오차 영향: 잡음·튐이 있을 때와 없을 때 목표 차이 (cm) 중앙값 / p99 / 3cm 넘는 비율
  JUMP 관절 목표가 한 프레임에 15도 넘게 바뀐 횟수 (분당, 연결 이후)
  IK   IK 오차 3cm 넘는 비율 (로봇이 못 가는 목표. 지금 방식은 팔꿈치 높이와 절충해 1cm 안팎 오차가 정상)
  ARM  팔 길이 추정 오차 (%, 새 방식만)
  GRIP 그리퍼 열림/닫힘 일치율 (10초 이후)
실행: python sim_eval.py [N=100] [--workers 6]
"""
import argparse
import csv
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
FPS, DUR = 20.0, 20.0


def rot(axis, deg):
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    x, y, z = axis
    return np.array([[c + x * x * (1 - c), x * y * (1 - c) - z * s, x * z * (1 - c) + y * s],
                     [y * x * (1 - c) + z * s, c + y * y * (1 - c), y * z * (1 - c) - x * s],
                     [z * x * (1 - c) - y * s, z * y * (1 - c) + x * s, c + z * z * (1 - c)]])


def smooth_track(rng, n, lo, hi, t):
    """lo~hi 사이를 천천히 오가는 값 (0.05~0.35Hz 사인 3개 합)."""
    x = np.zeros(n)
    for _ in range(3):
        x += rng.uniform(0.3, 1.0) * np.sin(2 * np.pi * rng.uniform(0.05, 0.35) * t + rng.uniform(0, 6.3))
    x = (x - x.min()) / (np.ptp(x) + 1e-9)
    return lo + (hi - lo) * x


def human_arm(theta, psi, eps, a, b):
    """몸 좌표(앞, 왼쪽, 위), 오른쪽 어깨 원점. theta: 아래(0)~앞 수평(90)~위, psi: 왼쪽(+)/오른쪽(-) 방향,
    eps: 팔꿈치 굽힘. 반환 (팔꿈치, 손바닥 중심)."""
    th, ps, ep = np.radians(theta), np.radians(psi), np.radians(eps)
    u = np.array([np.sin(th) * np.cos(ps), np.sin(th) * np.sin(ps), -np.cos(th)])
    r = np.array([np.cos(ps), np.sin(ps), 0.6])
    w = r - np.dot(r, u) * u
    w /= np.linalg.norm(w)
    E = a * u
    f = np.cos(ep) * u + np.sin(ep) * w
    return E, E + b * f


def make_trial(seed, reference=False):
    rng = np.random.default_rng(seed)
    p = dict(a=rng.uniform(0.24, 0.36), b=rng.uniform(0.27, 0.40), sw=rng.uniform(0.32, 0.44),
             dist=rng.uniform(0.7, 1.5), dx=rng.uniform(-0.15, 0.15), dy=rng.uniform(-0.2, 0.2),
             yaw=rng.uniform(-30, 30), tilt=rng.uniform(0, 15),
             fist=rng.uniform(0.95, 1.30), open=rng.uniform(1.50, 2.00))
    if reference:
        p.update(a=0.29, b=0.31, sw=0.38, dist=1.0, dx=0.0, dy=0.0, yaw=0.0, tilt=0.0)
    n = int(FPS * DUR)
    t = np.arange(n) / FPS
    mot = dict(theta=smooth_track(rng, n, 20, 95, t), psi=smooth_track(rng, n, -35, 35, t),
               eps=smooth_track(rng, n, 10, 110, t))
    # 쥐기: 2~6초마다 전환, 0.2초에 걸쳐
    closed = np.zeros(n, bool)
    k, state = 0, False
    while k < n:
        dur = int(rng.uniform(2, 6) * FPS)
        closed[k:k + dur] = state
        state, k = not state, k + dur
    return p, t, mot, closed, rng


def geometry(p, mot):
    """카메라 좌표 (x 오른쪽, y 아래, z 앞)로 오른쪽/왼쪽 어깨, 팔꿈치, 손바닥 궤적과 위 방향."""
    # 몸 -> 카메라: 사람이 카메라를 보고 서 있음 = 몸 앞 = 카메라 -z, 몸 왼쪽 = 카메라 +x, 몸 위 = 카메라 -y
    B = np.column_stack([(0, 0, -1.0), (1.0, 0, 0), (0, -1.0, 0)])  # 열: 몸 앞/왼쪽/위가 카메라에서 어떤 벡터인지
    B = rot([0, -1, 0], p["yaw"]) @ B                              # 몸을 수직축 기준으로 돌림
    C = rot([1, 0, 0], -p["tilt"])                                 # 카메라 숙임 (카메라 좌표로 보면 세상이 반대로)
    Rsh = np.array([p["dx"], p["dy"], p["dist"]])
    up_cam = C @ np.array([0, -1.0, 0])
    Lsh = Rsh + B @ np.array([0, p["sw"], 0])
    E, H = [], []
    for th, ps, ep in zip(mot["theta"], mot["psi"], mot["eps"]):
        e, h = human_arm(th, ps, ep, p["a"], p["b"])
        E.append(Rsh + B @ e)
        H.append(Rsh + B @ h)
    tr = lambda X: np.asarray(X) @ C.T
    return tr(Rsh), tr(Lsh), tr(E), tr(H), up_cam


def depth_noise(rng, P):
    z = P[..., 2:3]
    return P + rng.normal(0, 1, P.shape) * (0.002 + 0.0025 * z ** 2) * np.array([0.5, 0.5, 1.0])


def run(seed):
    import body_teleop as bt
    import ee_teleop as ee
    import rs_teleop as rt
    from so101_kin import SO101Kinematics
    import arm_teleop as at
    kin = SO101Kinematics()
    lim = at.load_robot_limits("my_follower")
    limits = {j: (-lim[j], lim[j]) for j in at.ARM_JOINTS}
    cam = bt.Depth3D(607.6, 607.5, 328.4, 244.0, 640, 480)

    p, t, mot, closed, rng = make_trial(seed)
    pref, *_ = make_trial(seed, reference=True)
    Rs, Ls, E, H, up = geometry(p, mot)
    Rs_r, Ls_r, E_r, H_r, up_r = geometry(pref, mot)
    n = len(t)
    L_true = p["a"] + p["b"]
    proj = lambda X: (X[0] / X[2] * cam.fx + cam.ppx, X[1] / X[2] * cam.fy + cam.ppy)

    # ---- 측정 오차 만들기 (두 방식 공통 사건) ----
    rngm = np.random.default_rng(seed + 10_000)
    H_meas = depth_noise(rngm, H)
    glitch = np.zeros(n)                    # 손바닥 깊이 튐 (m, 뒤로)
    for k in np.where(np.diff(closed.astype(int)) == 1)[0]:           # 쥐는 순간
        if rngm.random() < (0.55 if H[k, 2] > 1.0 else 0.15):
            L = int(rngm.integers(1, 7))
            glitch[k:k + L] = rngm.uniform(0.25, 0.5)
    sh_px = np.array(proj(Rs))
    sw_px = abs(proj(Ls)[0] - sh_px[0])
    occl = np.array([np.hypot(*(np.array(proj(H[k])) - sh_px)) < 0.6 * sw_px and H[k, 2] < Rs[2] - 0.1
                     for k in range(n)])                              # 손이 화면에서 어깨 앞을 가림
    mask_ok = rngm.random(n) < 0.85                                   # 새 방식: 가림 픽셀 제외 성공
    fit_ok = rngm.random(n) < 0.85                                    # 새 방식: 가장 가까운 무리 선택이 튐을 버림
    open_true = np.where(closed, p["fist"], p["open"]) + rngm.normal(0, 0.04, n)

    def ik(target, q):
        return kin.ik_position(target, dict(q), limits, ee.IK_POINT)

    start = dict(ee.SIM_START)

    # ---- 새 방식 ----
    skip = int(2 * FPS)        # 처음 2초(필터/팔 길이 학습, 몸 기준 잡기)는 제외. 이 순간 연결(몸 방향 고정)
    def new_run(noisy, Rs_, Ls_, H_, Hm, up_):
        torso = bt.Torso(cam, up_)
        kf, arm, grip = bt.QKalman(), bt.ArmLength(), bt.GripNorm()
        rngl = np.random.default_rng(seed + 20_000)
        az, q, out = None, dict(start), []
        gst = {}
        for k in range(n):
            now = t[k]
            ms = {}
            W = np.linalg.norm(Ls_ - Rs_)
            dn = -bt.unit(up_) * bt.Torso.DOWN * W            # 가슴점: 어깨에서 안쪽 INNER, 아래 DOWN
            chest = {"L": Ls_ + bt.Torso.INNER * (Rs_ - Ls_) + dn, "R": Rs_ + bt.Torso.INNER * (Ls_ - Rs_) + dn}
            for key, S in (("R", chest["R"]), ("L", chest["L"])):
                meas_S = depth_noise(rngl, S) if noisy else S.copy()
                if noisy and key == "R" and occl[k]:
                    meas_S = None if mask_ok[k] else np.array([S[0], S[1], H_[k, 2]])
                ms[key] = meas_S
            torso.observe(ms["L"], ms["R"], now)
            if k == skip:
                torso.lock()                     # 실제 코드처럼 연결 순간 몸 방향 고정
            if not torso.ready:
                out.append((None, dict(q), 1.0, False))
                continue
            palm, qual = (Hm[k].copy(), 0.8) if noisy else (H_[k].copy(), 0.9)
            if noisy and glitch[k] > 0:
                if fit_ok[k]:
                    qual = 0.4
                else:
                    palm[2] += glitch[k] * 0.5
                    qual = 0.45
            hp = kf(palm, qual, now)
            if qual > 0.5:
                El = depth_noise(rngl, E[k]) if noisy else E[k]
                arm.add(torso.origin, El if Rs_ is Rs else E_r[k], palm)
            L = arm.value if noisy else (L_true if Rs_ is Rs else pref["a"] + pref["b"])
            F = torso.frame()
            nn = F @ (hp - torso.origin) / L
            target, az = bt.hand_to_target(nn, az)
            qd, err = ik(target, q)
            o = open_true[k] if noisy else np.where(closed, p["fist"], p["open"])[k]
            g = grip(o, now, reliable=qual > 0.5)
            out.append((target, qd, err, g == 0.0))
            for j in at.ARM_JOINTS:
                q[j] = qd[j]
        return out, arm.value

    # ---- 지금 방식 (rs_teleop: ego, 어깨 기준, 연결 순간 기준 상대 이동) ----
    def old_run(noisy, Rs_, H_, Hm, up_):
        E_ = E if Rs_ is Rs else E_r
        f_el = ee.OneEuro(ee.TARGET_MIN_CUTOFF, ee.TARGET_BETA)
        ref_el, ref_ez = None, float(kin.fk(rt.HOME_Q, "elbow_flex")[2, 3])
        M = rt.axes_matrix(np.array([0, 0, -1.0]), up_)
        f_sh, f_pos = ee.OneEuro(0.5, 0.0), ee.OneEuro(ee.TARGET_MIN_CUTOFF, ee.TARGET_BETA)
        sh, sh_bad, pos, pos_bad = None, 0, None, 0
        rngl = np.random.default_rng(seed + 20_000)
        wp = kin.fk(rt.HOME_Q, ee.IK_POINT)[:3, 3]
        ref, q, out, gst = None, dict(rt.HOME_Q), [], {}
        for k in range(n):
            now = t[k]
            s_raw = depth_noise(rngl, Rs_) if noisy else Rs_.copy()
            if noisy and occl[k]:
                s_raw = np.array([Rs_[0], Rs_[1], H_[k, 2]])
            if sh is None or np.linalg.norm(s_raw - sh) < 0.10 or sh_bad >= 10:
                if sh_bad >= 10:
                    f_sh.reset()
                sh, sh_bad = f_sh(s_raw, now), 0
            else:
                sh_bad += 1
            p3 = Hm[k].copy() if noisy else H_[k].copy()
            if noisy:
                p3[2] += glitch[k]
            if pos is not None and np.linalg.norm(p3 - pos) > rt.POS_JUMP and pos_bad < 3:
                p3, pos_bad = pos, pos_bad + 1
            else:
                pos, pos_bad = p3, 0
            p3f = f_pos(p3 - sh, now)
            if ref is None:
                ref = p3f.copy()
            dlt = M @ (p3f - ref)
            rad, z = rt.clamp_cyl(np.hypot(wp[0], wp[1]) + rt.S_FWD * dlt[0], wp[2] + rt.S_UP * dlt[2])
            az = np.arctan2(wp[1], wp[0]) + np.radians(rt.PAN_DEG_PER_M * dlt[1])
            target = np.array([rad * np.cos(az), rad * np.sin(az), z])
            # rs_teleop 기본(--elbow-weight 1): 로봇 팔꿈치 높이가 사람 팔꿈치 높이 변화를 따름
            el_m = (depth_noise(rngl, E_[k]) if noisy else E_[k]) - sh
            el_h = float(f_el(np.array([np.dot(el_m, rt.at.unit(up_))]), now)[0])
            if ref_el is None:
                ref_el = el_h
            ez_t = float(np.clip(ref_ez + rt.S_EL * (el_h - ref_el), *rt.Z_EL_RANGE))
            qd, err = kin.ik_position(target, dict(q), limits, ee.IK_POINT, elbow_z=ez_t, elbow_w=1.0, reg=3e-3)
            o = open_true[k] if noisy else np.where(closed, p["fist"], p["open"])[k]
            f = np.clip((o - 0.86) / (1.75 - 0.86), 0, 1)        # gripper_calib.json 없을 때 기본값
            gp = rt.open_gripper(f * 100, gst, 1 / FPS)
            out.append((target, qd, err, gp < 5.0))
            for j in at.ARM_JOINTS:
                q[j] = qd[j]
        return out

    res = {"seed": seed, **{k: round(float(v), 3) for k, v in p.items()}, "L_true": round(L_true, 3)}
    new_clean, _ = new_run(False, Rs, Ls, H, H, up)
    new_ref, _ = new_run(False, Rs_r, Ls_r, H_r, H_r, up_r)
    new_noisy, L_est = new_run(True, Rs, Ls, H, H_meas, up)
    old_clean = old_run(False, Rs, H, H, up)
    old_ref = old_run(False, Rs_r, H_r, H_r, up_r)
    old_noisy = old_run(True, Rs, H, H_meas, up)
    for name, clean, ref, noisy in (("new", new_clean, new_ref, new_noisy), ("old", old_clean, old_ref, old_noisy)):
        arr = lambda seq: np.array([o[0] if o[0] is not None else [np.nan] * 3 for o in seq[skip:]])
        tc, tr_, tn = arr(clean), arr(ref), arr(noisy)
        inv = np.linalg.norm(tc - tr_, axis=1) * 100
        rob = np.linalg.norm(tn - tc, axis=1) * 100
        inv, rob = inv[~np.isnan(inv)], rob[~np.isnan(rob)]
        qn = np.array([[o[1][j] for j in at.ARM_JOINTS[:3]] for o in noisy])
        jumps = int((np.abs(np.diff(qn[skip:], axis=0)).max(axis=1) > 15).sum())     # 연결(skip) 이후만
        ikbad = float(np.mean([o[2] > 0.03 for o in noisy[skip:]]))
        g_ok = float(np.mean([o[3] == c for o, c in zip(noisy[int(10 * FPS):], closed[int(10 * FPS):])]))
        res.update({f"{name}_inv_med": round(float(np.median(inv)), 2), f"{name}_inv_p95": round(float(np.percentile(inv, 95)), 2),
                    f"{name}_rob_med": round(float(np.median(rob)), 2), f"{name}_rob_p99": round(float(np.percentile(rob, 99)), 2),
                    f"{name}_rob_gt3": round(float(np.mean(rob > 3)), 4),
                    f"{name}_jump_pm": round(jumps / (DUR / 60), 2), f"{name}_ik_bad": round(ikbad, 4),
                    f"{name}_grip_acc": round(g_ok, 4)})
    res["arm_err_pct"] = round(abs(L_est - L_true) / L_true * 100, 2)
    res["glitches"] = int((np.diff((glitch > 0).astype(int)) == 1).sum())
    res["occl_pct"] = round(float(occl.mean()) * 100, 1)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("n", nargs="?", type=int, default=100)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    seeds = list(range(1, args.n + 1))
    with Pool(args.workers) as pool:
        rows = []
        for i, r in enumerate(pool.imap_unordered(run, seeds), 1):
            rows.append(r)
            print(f"[{i}/{args.n}] seed {r['seed']}: INV old {r['old_inv_med']:.1f} new {r['new_inv_med']:.1f} cm | "
                  f"ROB p99 old {r['old_rob_p99']:.1f} new {r['new_rob_p99']:.1f} cm | grip old {r['old_grip_acc']:.2f} "
                  f"new {r['new_grip_acc']:.2f}", flush=True)
    rows.sort(key=lambda r: r["seed"])
    out = HERE / "sim_results.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    keys = ["inv_med", "inv_p95", "rob_med", "rob_p99", "rob_gt3", "jump_pm", "ik_bad", "grip_acc"]
    summ = {k: {s: [float(np.median([r[f"{s}_{k}"] for r in rows])), float(np.percentile([r[f"{s}_{k}"] for r in rows], 90))]
                for s in ("old", "new")} for k in keys}
    summ["arm_err_pct"] = [float(np.median([r["arm_err_pct"] for r in rows])), float(np.percentile([r["arm_err_pct"] for r in rows], 90))]
    (HERE / "sim_summary.json").write_text(json.dumps(summ, indent=1))
    print("\n== 시험", len(rows), "회: 중앙값 [90백분위] ==")
    for k in keys:
        print(f"{k:9s} old {summ[k]['old'][0]:8.3f} [{summ[k]['old'][1]:8.3f}]   new {summ[k]['new'][0]:8.3f} [{summ[k]['new'][1]:8.3f}]")
    print(f"arm_err%  new {summ['arm_err_pct'][0]:.2f} [{summ['arm_err_pct'][1]:.2f}]")
    print("결과:", out)


if __name__ == "__main__":
    sys.exit(main())
