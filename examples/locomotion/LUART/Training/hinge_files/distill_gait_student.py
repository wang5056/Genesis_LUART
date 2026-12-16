"""
Phase 2: distill the privileged TEACHER (46-d, knows base linear velocity) into a
deployable STUDENT (43-d, blind to global velocity) via online DAgger:
the student drives the robot, the teacher labels each visited state with its
action, and the student regresses to it.

Saves logs/height_student/model_<it>.pt (rsl_rl-loadable: model_state_dict with
actor.* keys) + cfgs.pkl (num_obs=43, teacher_student=True) so eval_keyboard /
eval_suite / select_best_ckpt can load it directly.

Usage: python distill_student_ts.py [--teacher_ckpt N] [--iters 400]
"""
import os
os.environ['PYOPENGL_PLATFORM'] = 'glx'
import sys, glob, pickle, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import torch.nn as nn
import torch._dynamo  # noqa
import genesis as gs

DEVICE = 'cuda:0'
TEACHER_EXP = 'walking_full_teacher'
STUDENT_EXP = 'walking_full_student'
TEACHER_DIM, STUDENT_DIM, ACT = 44, 41, 8


def mlp(inp, out, hid=(512, 256, 128)):
    layers, last = [], inp
    for h in hid:
        layers += [nn.Linear(last, h), nn.ELU()]
        last = h
    layers += [nn.Linear(last, out)]
    return nn.Sequential(*layers)


def load_actor_from_ckpt(path, inp, out):
    ck = torch.load(path, map_location=DEVICE, weights_only=False)
    sd = ck['model_state_dict'] if 'model_state_dict' in ck else ck
    net = mlp(inp, out)
    net.load_state_dict({k[len('actor.'):]: v for k, v in sd.items() if k.startswith('actor.')})
    return net.eval().to(DEVICE)


@torch.no_grad()
def eval_student(env, student, cmd_h, steps=150, cmd_vx=0.5):
    env.reset()
    N = env.num_envs
    alive = torch.ones(N, dtype=torch.bool, device=DEVICE)
    vx = torch.zeros(N, device=DEVICE); cnt = torch.zeros(N, device=DEVICE)
    for _ in range(steps):
        env.commands[:, 0] = cmd_vx; env.commands[:, 1] = 0; env.commands[:, 2] = 0; env.commands[:, 3] = cmd_h
        a = student(env.get_observations()[0])
        env.step(a)
        vx += env.base_lin_vel[:, 0] * alive; cnt += alive.float(); alive &= ~env.reset_buf.bool()
    return (vx / cnt.clamp(min=1))[cnt > 0].mean().item(), alive.float().mean().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--teacher_exp', type=str, default=TEACHER_EXP)
    ap.add_argument('--student_exp', type=str, default=STUDENT_EXP)
    ap.add_argument('--teacher_ckpt', type=int, default=-1, help='-1 = latest teacher checkpoint')
    ap.add_argument('--iters', type=int, default=400)
    ap.add_argument('--num_envs', type=int, default=4096)
    ap.add_argument('--steps', type=int, default=24)
    ap.add_argument('--save', type=int, default=50)
    ap.add_argument('--lr', type=float, default=1e-3)
    args = ap.parse_args()
    TEACHER_EXP_, STUDENT_EXP_ = args.teacher_exp, args.student_exp

    gs.init(backend=gs.gpu, logging_level='warning')

    env_cfg, obs_cfg, reward_cfg, command_cfg = pickle.load(open(f'logs/{TEACHER_EXP_}/cfgs.pkl', 'rb'))
    obs_cfg = dict(obs_cfg); obs_cfg['num_obs'] = STUDENT_DIM       # student actor blind to global vel
    env_cfg = dict(env_cfg); env_cfg['teacher_student'] = True
    cmd_h = float(reward_cfg.get('base_height_target', 0.18))

    if env_cfg.get('hinge_joint_names'):
        from reward_wrapper_gait_hinge_ts import Go2
        print('[distill] HINGE teacher-student env', flush=True)
    else:
        from reward_wrapper_gait_ts import Go2
        print('[distill] rigid teacher-student env', flush=True)
    env = Go2(num_envs=args.num_envs, env_cfg=env_cfg, obs_cfg=obs_cfg, reward_cfg=reward_cfg,
              command_cfg=command_cfg, show_viewer=False, eval=False, debug=False)

    tck = sorted(glob.glob(f'logs/{TEACHER_EXP_}/model_*.pt'), key=lambda p: int(p.split('_')[-1].split('.')[0]))
    tpath = tck[-1] if args.teacher_ckpt < 0 else f'logs/{TEACHER_EXP_}/model_{args.teacher_ckpt}.pt'
    teacher = load_actor_from_ckpt(tpath, TEACHER_DIM, ACT)
    print(f'teacher: {tpath}', flush=True)

    student = mlp(STUDENT_DIM, ACT).to(DEVICE)
    opt = torch.optim.Adam(student.parameters(), lr=args.lr)

    os.makedirs(f'logs/{STUDENT_EXP_}', exist_ok=True)
    pickle.dump([env_cfg, obs_cfg, reward_cfg, command_cfg], open(f'logs/{STUDENT_EXP_}/cfgs.pkl', 'wb'))

    def save(it):
        sd = {f'actor.{k}': v for k, v in student.state_dict().items()}
        torch.save({'model_state_dict': sd, 'iter': it}, f'logs/{STUDENT_EXP_}/model_{it}.pt')

    env.reset()
    env.step(torch.zeros((args.num_envs, ACT), device=DEVICE))  # warm-up so teacher_obs_buf is populated
    for it in range(args.iters + 1):
        losses = []
        for _ in range(args.steps):
            s_obs = env.get_observations()[0]          # (N,43) student
            t_obs = env.teacher_obs_buf                # (N,46) teacher (always populated)
            with torch.no_grad():
                a_teacher = teacher(t_obs)
            a_student = student(s_obs)
            loss = ((a_student - a_teacher) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            env.step(a_student.detach())               # DAgger: student drives
            losses.append(loss.item())
        if it % 10 == 0:
            fwd, surv = eval_student(env, student, cmd_h)
            print(f'distill it {it:>4} | loss {np.mean(losses):.4f} | student fwd_vel {fwd:.3f} surv {surv:.2f}', flush=True)
        if it % args.save == 0:
            save(it)
    save(args.iters)
    print('DISTILL_DONE', flush=True)


if __name__ == '__main__':
    main()
