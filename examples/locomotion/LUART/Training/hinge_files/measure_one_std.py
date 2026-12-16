"""Measure command tracking for ONE model (isolated process), capturing the ACROSS-ENV
mean AND std of the steady-state achieved rate at each command -> real error bars for the
command-tracking score. Resolves the grid cell (count N, stiffness k) to whichever trained
exp exists: c{N}k{K}  ->  h{N} (if K=5)  ->  k{K} (if N=4)  ->  h4 (N=4,K=5).
Writes sweep_meas_std/{gait}_c{N}k{K}.json = {gait,count,k,exp,data:{fb,turn:{cmd:[mean,std]}}}.
Usage: python measure_one_std.py --gait walking --count 4 --k 5"""
import os, sys, json, glob, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import genesis as gs
import gait_sim2sim as gsim
from gait_sim2sim import make_env, load_actor

gsim.N = 256                       # more envs -> a meaningful across-env std
FB = [0.5, 0.75, 1.0, -0.5, -0.75, -1.0]
TURN = [0.25, 0.375, 0.5, -0.25, -0.375, -0.5]
SKIP = 80                          # discard transient before averaging (T_STEPS=250)


def resolve_exp(gait, n, k):
    """Grid cell -> trained student exp name (reuse existing h/k runs where they coincide)."""
    if n == 0:                                   # count=0 sentinel -> the FULL (rigid) reference
        return f'{gait}_full_student' if glob.glob(f'logs/{gait}_full_student/model_*.pt') else None
    for cand in ([f'{gait}_hinge_c{n}k{k}'] +
                 ([f'{gait}_hinge_h{n}'] if k == 5 else []) +
                 ([f'{gait}_hinge_k{k}'] if n == 4 else []) +
                 ([f'{gait}_hinge_h4'] if (n == 4 and k == 5) else [])):
        if glob.glob(f'logs/{cand}_student/model_*.pt'):
            return f'{cand}_student'
    return None


@torch.no_grad()
def drive_std(env, actor, axis, cmd, h):
    """Per-ENV steady-state achieved rate -> (mean, std) across envs."""
    env.reset()
    acc = None; cnt = 0
    for t in range(gsim.T_STEPS):
        env.commands[:, 0] = cmd if axis == 'vx' else 0.0
        env.commands[:, 1] = 0.0
        env.commands[:, 2] = cmd if axis == 'yaw' else 0.0
        env.commands[:, 3] = h
        obs, _ = env.get_observations()
        env.step(actor(obs))
        if t >= SKIP:
            v = env.base_lin_vel[:, 0] if axis == 'vx' else env.base_ang_vel[:, 2]
            acc = v.clone() if acc is None else acc + v
            cnt += 1
    per_env = (acc / max(cnt, 1)).cpu().numpy()       # (N,) each env's steady-state rate
    return float(per_env.mean()), float(per_env.std())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gait', required=True)
    ap.add_argument('--count', type=int, required=True)
    ap.add_argument('--k', type=float, required=True)
    a = ap.parse_args()
    kk = int(a.k) if a.k == int(a.k) else a.k
    os.makedirs('sweep_meas_std', exist_ok=True)
    out = f'sweep_meas_std/{a.gait}_c{a.count}k{kk}.json'
    if os.path.exists(out):
        print(f'[skip] {out} exists', flush=True); return
    exp = resolve_exp(a.gait, a.count, kk)
    if exp is None:
        print(f'[skip] no trained model for {a.gait} count={a.count} k={kk}', flush=True); return

    gs.init(backend=gs.gpu, logging_level='warning')
    env, cfgs = make_env(exp)
    h = float(cfgs[2].get('base_height_target', 0.18))
    actor, _ = load_actor(exp, env.num_obs, env.num_actions)
    d = {'fb': {}, 'turn': {}}
    for c in FB:
        d['fb'][f'{c}'] = drive_std(env, actor, 'vx', c, h)
    for c in TURN:
        d['turn'][f'{c}'] = drive_std(env, actor, 'yaw', c, h)
    json.dump({'gait': a.gait, 'count': a.count, 'k': kk, 'exp': exp, 'data': d},
              open(out, 'w'), indent=2)
    print(f'  {a.gait} c{a.count}k{kk} [{exp}]: '
          f'fb+1.0={d["fb"]["1.0"][0]:+.3f}±{d["fb"]["1.0"][1]:.3f}  '
          f'turn+0.5={d["turn"]["0.5"][0]:+.3f}±{d["turn"]["0.5"][1]:.3f}', flush=True)


if __name__ == '__main__':
    main()
