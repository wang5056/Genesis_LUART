"""
Paper-Fig.3-style sim-to-sim plots for the gait models (no height command).

For one gait (walking | crawling), loads the 3 teacher-student STUDENTS
(control / full / hinge) and, with the policy frozen, drives each at commanded
velocities Vx = +/-0.5, +/-0.75, +/-1.0 (forward/back) and yaw = +/-0.5,0.75,1.0
(in-place rotation), recording the resulting sim trajectories.

Outputs (figs/):
  fig_sim2sim_<gait>.png        command-vs-achieved velocity (fwd/back + rotation),
                                3 variants + ideal y=x  (the headline comparison)
  fig_traj_<gait>.png           paper-Fig.3-style displacement-time trajectories
                                (actual solid vs commanded-ideal dashed), per variant
  sim2sim_<gait>.json           raw numbers

Usage: python gait_sim2sim.py --gait walking
"""
import os
os.environ['PYOPENGL_PLATFORM'] = 'glx'
import sys, json, pickle, argparse, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import torch._dynamo  # noqa
import genesis as gs
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DEVICE = 'cuda:0'
N = 64
DT = 1.0 / 25.0          # control step (control_freq=25)
T_STEPS = 250            # ~10 s
VCMDS = [-1.0, -0.75, -0.5, 0.5, 0.75, 1.0]
VARIANTS = [('control', 'Control', 'tab:gray'),
            ('full', 'Full (ours)', 'tab:red'),
            ('hinge', 'Reviewer (hinge)', 'tab:blue')]


def make_env(exp):
    env_cfg, obs_cfg, reward_cfg, command_cfg = pickle.load(open(f'logs/{exp}/cfgs.pkl', 'rb'))
    env_cfg['episode_length_s'] = 1e6
    if env_cfg.get('hinge_joint_names'):
        from reward_wrapper_gait_hinge_ts import Go2
    else:
        from reward_wrapper_gait_ts import Go2
    env = Go2(num_envs=N, env_cfg=env_cfg, obs_cfg=obs_cfg, reward_cfg=reward_cfg,
              command_cfg=command_cfg, show_viewer=False, eval=True, debug=False)
    return env, (env_cfg, obs_cfg, reward_cfg, command_cfg)


def load_actor(exp, obs_dim, act_dim, hid=(512, 256, 128)):
    cands = sorted(glob.glob(f'logs/{exp}/model_*.pt'), key=lambda p: int(p.split('_')[-1].split('.')[0]))
    path = cands[-1]
    sd = torch.load(path, map_location=DEVICE, weights_only=False)
    sd = sd['model_state_dict'] if 'model_state_dict' in sd else sd
    layers, last = [], obs_dim
    for h in hid:
        layers += [torch.nn.Linear(last, h), torch.nn.ELU()]; last = h
    layers += [torch.nn.Linear(last, act_dim)]
    net = torch.nn.Sequential(*layers)
    net.load_state_dict({k[6:]: v for k, v in sd.items() if k.startswith('actor.')})
    return net.eval().to(DEVICE), path


@torch.no_grad()
def drive(env, actor, axis, cmd, h, skip=50):
    """axis 'vx' or 'yaw'. Measures the BODY-frame velocity the policy actually
    tracks (base_lin_vel[:,0] / base_ang_vel[:,2]), averaged over envs per step —
    robust to heading drift and episode resets. Returns the integrated
    displacement-time trace + the steady-state achieved rate (mean after `skip`)."""
    env.reset()
    vels = np.zeros(T_STEPS)
    for t in range(T_STEPS):
        env.commands[:, 0] = cmd if axis == 'vx' else 0.0
        env.commands[:, 1] = 0.0
        env.commands[:, 2] = cmd if axis == 'yaw' else 0.0
        env.commands[:, 3] = h
        obs, _ = env.get_observations()
        env.step(actor(obs))
        v = env.base_lin_vel[:, 0] if axis == 'vx' else env.base_ang_vel[:, 2]
        vels[t] = v.mean().item()
    rate = float(vels[skip:].mean())          # steady-state achieved velocity
    disp = np.cumsum(vels) * DT               # displacement-time (integrated body velocity)
    return disp, rate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gait', required=True, choices=['walking', 'crawling'])
    args = ap.parse_args()
    gs.init(backend=gs.gpu, logging_level='warning')
    os.makedirs('figs', exist_ok=True)

    data = {}
    traces = {}
    for v, label, _ in VARIANTS:
        exp = f'{args.gait}_{v}_student'
        if not glob.glob(f'logs/{exp}/model_*.pt'):
            print(f'[skip] {exp} not found', flush=True); continue
        env, cfgs = make_env(exp)
        h = float(cfgs[2].get('base_height_target', 0.18))
        actor, path = load_actor(exp, env.num_obs, env.num_actions)
        print(f'[{label}] {path}', flush=True)
        data[label] = {'vx': {}, 'yaw': {}}
        traces[label] = {'vx': {}, 'yaw': {}}
        for axis in ('vx', 'yaw'):
            for c in VCMDS:
                disp, slope = drive(env, actor, axis, c, h)
                data[label][axis][c] = slope
                traces[label][axis][c] = disp.tolist()
                print(f'  {axis} cmd {c:+.2f} -> achieved {slope:+.3f}', flush=True)
        del env, actor
    json.dump({'gait': args.gait, 'achieved': data}, open(f'sim2sim_{args.gait}.json', 'w'), indent=2)

    # ---- headline: commanded vs achieved, normalized to % of each model's MAX speed ----
    #   paper Fig.3 convention: command 1.0 = 100% of the robot's max speed, 0.75 = 75%, 0.5 = 50%.
    #   Each model + direction is normalized by its own |achieved at cmd +/-1.0| (= 100%), so the
    #   plot shows how linearly the achieved speed scales with the commanded fraction (ideal y=x).
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.2))
    for j, (axis, title) in enumerate([('vx', 'Forward / backward walking'),
                                       ('yaw', 'In-place rotation')]):
        ax[j].plot([-100, 100], [-100, 100], 'k--', lw=1, alpha=0.6, label='ideal (cmd = actual)')
        for v, label, col in VARIANTS:
            if label not in data:
                continue
            d = data[label][axis]
            vfwd = max(abs(d[max(d)]), 1e-3)      # achieved at cmd +1.0  -> 100% forward
            vbwd = max(abs(d[min(d)]), 1e-3)      # |achieved at cmd -1.0| -> 100% backward
            xs = sorted(d)
            xpct = [k * 100 for k in xs]
            ypct = [(d[k] / vfwd * 100 if k > 0 else d[k] / vbwd * 100) for k in xs]
            ax[j].plot(xpct, ypct, 'o-', color=col, lw=2, ms=6, label=label)
        ax[j].set_title(title); ax[j].set_xlabel('commanded speed (% of max)')
        ax[j].set_ylabel('achieved sim speed (% of max)')
        ax[j].set_xticks([-100, -75, -50, 0, 50, 75, 100]); ax[j].set_yticks([-100, -75, -50, 0, 50, 75, 100])
        ax[j].grid(alpha=0.3); ax[j].axhline(0, color='k', lw=0.5); ax[j].axvline(0, color='k', lw=0.5); ax[j].legend(fontsize=8)
    fig.suptitle(f'Sim-to-sim command tracking — {args.gait} gait  (1.0 = 100% of max speed; teacher-student students)', fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96]); fig.savefig(f'figs/fig_sim2sim_{args.gait}.png', dpi=150); plt.close(fig)

    # ---- paper Fig.3-style displacement-time trajectories (forward/back) ----
    labels = [l for _, l, _ in VARIANTS if l in traces]
    fig, ax = plt.subplots(1, max(len(labels), 1), figsize=(5 * max(len(labels), 1), 4.6), squeeze=False)
    tt = np.arange(1, T_STEPS + 1) * DT
    cmap = plt.cm.coolwarm
    for i, label in enumerate(labels):
        a = ax[0][i]
        for c in VCMDS:
            col = cmap((c - min(VCMDS)) / (max(VCMDS) - min(VCMDS)))
            a.plot(tt, traces[label]['vx'][c], color=col, lw=2)
            a.plot(tt, np.array(tt) * c, color=col, lw=1, ls='--', alpha=0.7)
        a.set_title(label); a.set_xlabel('time (s)'); a.set_ylabel('x displacement (m)'); a.grid(alpha=0.3)
    fig.suptitle(f'Displacement–time, forward/back {args.gait}  (commands = ±50/75/100% of max speed; solid = actual, dashed = commanded-ideal)', fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.95]); fig.savefig(f'figs/fig_traj_{args.gait}.png', dpi=150); plt.close(fig)
    print(f'wrote figs/fig_sim2sim_{args.gait}.png + fig_traj_{args.gait}.png', flush=True)


if __name__ == '__main__':
    main()
