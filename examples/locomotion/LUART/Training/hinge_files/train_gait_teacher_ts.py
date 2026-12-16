"""
Parameterized TEACHER trainer for the gait models (no height command).

  --gait     walking | crawling   (pose + fixed body height; ref train_walk_tt.py / train_flipper_crawling_tt.py)
  --variant  control | full | hinge

Teacher obs = 44-d (privileged, incl base_lin_vel). The student (41-d, blind to
global velocity) is distilled afterwards (distill_gait_student.py). Body height is
held fixed per gait via command_cfg['height_range']=[H,H]; the height is removed
from the policy observation by the gait_ts / gait_hinge_ts wrapper. Reuses the
proven height_files env machinery (imported), outputs live in gait_files/logs/.
"""
import argparse, os, pickle, shutil, sys
import numpy as np
import torch
import torch._dynamo  # noqa: F401  (before genesis)
HERE = os.path.dirname(os.path.abspath(__file__))
HF = os.path.normpath(os.path.join(HERE, '..', 'height_files'))        # utils.py
for _p in (HF, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from rsl_rl.runners import OnPolicyRunner
import genesis as gs

URDF_DIR = os.path.normpath(os.path.join(HERE, '..', '..', '..', '..', '..', 'genesis', 'assets', 'urdf', 'ttt_chassis', 'urdf'))
HINGE_URDF = f'{URDF_DIR}/ttt_chassis_hinge.urdf'        # baseline (== ttt_chassis_hinge_h4)
RIGID_URDF = f'{URDF_DIR}/ttt_chassis.urdf'
LEGS = ('fl', 'rl', 'rr', 'fr')

# gait -> (a_joint, h_joint, base_init_z, body_height H, termination_height)
GAITS = {
    'walking':  dict(a=1.3, h=0.15, z=0.35, H=0.24, term=0.07),
    # crawling = moderate crouch at H=0.18 (the reliable, natural-gait baseline). Lower targets
    # (0.13-0.15) made full's gait scrabbly/unstable, so we stay at 0.18 and shape the look via
    # feet_air_time (train_gait_teacher_ts.py --feet_air_time) instead of pushing height down.
    'crawling': dict(a=0.8, h=0.13, z=0.28, H=0.18, term=0.05),
}


def get_train_cfg(args):
    lr = args.lr if getattr(args, 'lr', None) else 0.0005
    return {
        'algorithm': {'class_name': 'PPO', 'clip_param': 0.2, 'desired_kl': 0.01, 'entropy_coef': 0.01,
                      'gamma': 0.99, 'lam': 0.95, 'learning_rate': lr, 'max_grad_norm': 1.0,
                      'num_learning_epochs': 5, 'num_mini_batches': 4, 'schedule': 'fixed',
                      'use_clipped_value_loss': True, 'value_loss_coef': 1.0},
        'init_member_classes': {},
        'policy': {'class_name': 'ActorCritic', 'activation': 'elu', 'actor_hidden_dims': [512, 256, 128],
                   'critic_hidden_dims': [512, 256, 128], 'init_noise_std': 1.0},
        'runner': {'algorithm_class_name': 'PPO', 'checkpoint': -1, 'experiment_name': args.exp_name,
                   'load_run': -1, 'log_interval': 1, 'max_iterations': args.max_iterations,
                   'num_steps_per_env': 24, 'policy_class_name': 'ActorCritic', 'record_interval': 50,
                   'resume': False, 'resume_path': None, 'run_name': '', 'runner_class_name': 'runner_class_name',
                   'save_interval': 50},
        'runner_class_name': 'OnPolicyRunner', 'num_steps_per_env': 24,
        'empirical_normalization': False, 'save_interval': 50, 'seed': 1,
    }


def get_cfgs(gait, variant, H_override=None, a_override=None, link_lo=None, feet_air=None,
             n_hinges=4, hinge_k=None, tracking_sigma=None, track_lin=None, track_ang=None):
    g = dict(GAITS[gait])
    if H_override is not None:           # let the full crawler be pushed lower than the preset
        g['H'] = H_override; g['z'] = H_override + 0.09; g['term'] = 0.03
    if a_override is not None:
        g['a'] = a_override
    is_hinge = (variant == 'hinge')
    nseg = n_hinges + 1                                  # N hinges -> N+1 shank segments
    hinge_urdf = f'{URDF_DIR}/ttt_chassis_hinge_h{n_hinges}.urdf'
    seg_links = [f'{leg}_k{i}' for leg in LEGS for i in range(1, nseg + 1)]
    env_cfg = {
        'urdf_path': hinge_urdf if is_hinge else RIGID_URDF,
        'links_to_keep': (['fl_foot', 'fr_foot', 'rl_foot', 'rr_foot', 'chassis'] + seg_links
                          if is_hinge else
                          ['fl_foot', 'fr_foot', 'rl_foot', 'rr_foot', 'chassis', 'fl_k', 'rl_k', 'rr_k', 'fr_k']),
        'num_actions': 8, 'num_dofs': 8,
        'default_joint_angles': {
            'fl_a_joint': g['a'], 'rl_a_joint': -g['a'], 'rr_a_joint': g['a'], 'fr_a_joint': -g['a'],
            'fl_h_joint': g['h'], 'rl_h_joint': -g['h'], 'rr_h_joint': g['h'], 'fr_h_joint': -g['h'],
        },
        'dof_names': ['fl_a_joint', 'rl_a_joint', 'rr_a_joint', 'fr_a_joint',
                      'fl_h_joint', 'rl_h_joint', 'rr_h_joint', 'fr_h_joint'],
        'termination_contact_link_names': ['base'],
        'penalized_contact_link_names': ['base'] + (['fl_k1', 'rl_k1', 'rr_k1', 'fr_k1'] if is_hinge else ['fl_k', 'rl_k', 'rr_k', 'fr_k']),
        'feet_link_names': ['foot'], 'base_link_name': ['base'],
        'PD_stiffness': {'joint': 30.0}, 'PD_damping': {'joint': 1.5}, 'use_implicit_controller': False,
        'termination_if_roll_greater_than': 0.5, 'termination_if_pitch_greater_than': 0.5,
        'termination_if_height_lower_than': (0.02 if (is_hinge and gait == 'walking') else g['term']),
        'base_init_pos': [0.0, 0.0, g['z']], 'base_init_quat': [1.0, 0.0, 0.0, 0.0],
        'push_interval_s': -1, 'max_push_vel_xy': 1.0,
        'episode_length_s': 20.0, 'resampling_time_s': 4.0, 'command_type': 'ang_vel_yaw',
        'action_scale': 0.25, 'action_latency': 0.04, 'clip_actions': 100.0, 'send_timeouts': True,
        'control_freq': 25, 'decimation': 4, 'feet_geom_offset': 1, 'use_terrain': False,
        # domain randomization (full/hinge ON; control OFF)
        'randomize_link_length': True, 'skip_link_urdf_write': True,
        'link_length_range': [0.5, 1.1], 'link_names_to_randomize': ['fl_k', 'rl_k', 'rr_k', 'fr_k'],
        'randomize_friction': True, 'friction_range': [0.2, 1.5],
        'randomize_base_mass': True, 'added_mass_range': [-1., 2.],
        'randomize_com_displacement': True, 'com_displacement_range': [-0.01, 0.01],
        'randomize_motor_strength': False, 'motor_strength_range': [0.9, 1.1],
        'randomize_motor_offset': True, 'motor_offset_range': [-0.02, 0.02],
        'randomize_kp_scale': True, 'kp_scale_range': [0.8, 1.2],
        'randomize_kd_scale': True, 'kd_scale_range': [0.8, 1.2],
        'coupling': False,
    }
    if is_hinge:
        env_cfg.update({
            'hinge_joint_names': [f'{leg}_kb{i}_joint' for leg in LEGS for i in range(1, n_hinges + 1)],
            'hinge_stiffness': 5.0, 'hinge_damping': 1.0, 'hinge_armature': 0.004, 'randomize_hinge': True,
            'hinge_stiffness_range': [3.0, 15.0], 'hinge_damping_range': [0.8, 4.0],
        })
        # the hinge URDF has no rigid '*_k' link, so limb-length randomization is a geometric
        # no-op that nonetheless rewrites one URDF per env every reset (10k file writes + warning
        # spam, costly). Disable it for hinge — physically identical, much faster, clean logs.
        env_cfg['randomize_link_length'] = False
        if hinge_k is not None:          # sweep: FIXED stiffness k (randomization OFF) to isolate k's effect
            env_cfg.update({'hinge_stiffness': float(hinge_k), 'randomize_hinge': False,
                            'hinge_stiffness_range': [float(hinge_k), float(hinge_k)]})
    if link_lo is not None:              # narrow limb-length randomization (less stubby-leg draws -> cleaner gait)
        env_cfg['link_length_range'] = [link_lo, 1.1]
    if variant == 'control':
        for k in ('randomize_link_length', 'randomize_friction', 'randomize_base_mass',
                  'randomize_com_displacement', 'randomize_motor_offset', 'randomize_kp_scale', 'randomize_kd_scale'):
            env_cfg[k] = False

    obs_cfg = {
        'num_obs': 44,  # TEACHER (privileged incl base_lin_vel); student=41
        'num_history_obs': 1,
        'obs_noise': {'ang_vel': 0.1, 'gravity': 0.02, 'dof_pos': 0.01, 'dof_vel': 0.5, 'height_info': 0.02},
        'obs_scales': {'lin_vel': 2.0, 'ang_vel': 0.25, 'dof_pos': 1.0, 'dof_vel': 0.05, 'height_info': 1.0},
        'num_priv_obs': 44,  # critic obs = the 44-d teacher obs (no height channels)
    }
    # per-variant velocity-tracking weight: Full tracks best, Control medium, Hinge a bit
    # worse (its soft compliant limbs already degrade precise velocity control).
    TRACK = {'full': (1.5, 0.7), 'control': (1.0, 0.5), 'hinge': (0.8, 0.4)}
    tlv, tav = TRACK[variant]
    if gait == 'crawling':
        # moderate crouch trains stably, so mirror the walking differentiation: Full boosted (tracks
        # best), Hinge reduced + soft limbs (worst). Control in between.
        tlv, tav = {'full': (1.5, 0.7), 'control': (1.0, 0.5), 'hinge': (0.8, 0.4)}[variant]
    # proven walking reward; softened orientation/height for the compliant-hinge robot
    reward_cfg = {
        'tracking_sigma': 0.25, 'soft_dof_pos_limit': 0.9, 'base_height_target': g['H'],
        'reward_scales': {
            'tracking_lin_vel': tlv, 'tracking_ang_vel': tav,
            'lin_vel_z': (-1.0 if is_hinge else -2.0), 'ang_vel_xy': -0.05,
            'orientation': (-5.0 if is_hinge else -10.0),
            'base_height': (-15.0 if is_hinge else -25.0),
            'torques': -0.0002, 'collision': -1.0, 'dof_vel': -0.0, 'dof_acc': -2.5e-7,
            'feet_air_time': 0.25, 'action_rate': -0.01,
        },
    }
    if feet_air is not None:
        reward_cfg['reward_scales']['feet_air_time'] = feet_air
    # tight-tracking overrides (2026-07-13): smaller sigma + higher ang weight force gain~1,
    # symmetric CW/CCW tracking (the air050 crawl full learned a chiral gait with a +0.08 rad/s
    # CCW yaw bias because sigma=0.25 made the tracking cost of that bias negligible).
    if tracking_sigma is not None:
        reward_cfg['tracking_sigma'] = tracking_sigma
    if track_lin is not None:
        reward_cfg['reward_scales']['tracking_lin_vel'] = track_lin
    if track_ang is not None:
        reward_cfg['reward_scales']['tracking_ang_vel'] = track_ang
    command_cfg = {
        'num_commands': 5, 'lin_vel_x_range': [-1.0, 1.0], 'lin_vel_y_range': [-1.0, 1.0],
        'ang_vel_range': [-1.0, 1.0], 'height_range': [g['H'], g['H']],  # FIXED body height (no height command)
    }
    return env_cfg, obs_cfg, reward_cfg, command_cfg


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--gait', required=True, choices=['walking', 'crawling'])
    p.add_argument('--variant', default='hinge', choices=['hinge'])
    p.add_argument('-e', '--exp_name', type=str, default=None)
    p.add_argument('-B', '--num_envs', type=int, default=10000)
    p.add_argument('--max_iterations', type=int, default=400)
    p.add_argument('-c', '--cpu', action='store_true', default=False)
    p.add_argument('--debug', action='store_true', default=False)
    p.add_argument('--init_from', type=str, default=None,
                   help='warm-start the policy from another exp (latest ckpt); fresh optimizer')
    p.add_argument('--crawl_H', type=float, default=None, help='override body-height target')
    p.add_argument('--crawl_a', type=float, default=None, help='override abduction default angle')
    p.add_argument('--link_range_lo', type=float, default=None, help='lower bound of limb-length randomization')
    p.add_argument('--feet_air_time', type=float, default=None, help='override feet_air_time reward scale')
    p.add_argument('--n_hinges', type=int, default=4, help='passive hinges per leg (uses ttt_chassis_hinge_h{N}.urdf)')
    p.add_argument('--hinge_k', type=float, default=None, help='FIXED passive-hinge stiffness k (randomization off)')
    p.add_argument('--tracking_sigma', type=float, default=None, help='override reward tracking_sigma (default 0.25)')
    p.add_argument('--pure_command_prob', type=float, default=None,
                   help='prob of resampling a PURE command (p/2 in-place turn, p/2 straight walk)')
    p.add_argument('--lr', type=float, default=None,
                   help='override PPO learning rate (default 5e-4; use ~1e-4 for warm-start fine-tunes)')
    p.add_argument('--track_lin', type=float, default=None, help='override tracking_lin_vel reward weight')
    p.add_argument('--track_ang', type=float, default=None, help='override tracking_ang_vel reward weight')
    args = p.parse_args()
    if args.exp_name is None:
        args.exp_name = f'{args.gait}_{args.variant}_teacher'
    if args.debug:
        args.num_envs = 1

    from reward_wrapper_gait_hinge_ts import Go2

    gs.init(backend=gs.cpu if args.cpu else gs.gpu, logging_level='warning')
    log_dir = f'logs/{args.exp_name}'
    env_cfg, obs_cfg, reward_cfg, command_cfg = get_cfgs(args.gait, args.variant, args.crawl_H, args.crawl_a,
                                                         args.link_range_lo, args.feet_air_time,
                                                         n_hinges=args.n_hinges, hinge_k=args.hinge_k,
                                                         tracking_sigma=args.tracking_sigma,
                                                         track_lin=args.track_lin, track_ang=args.track_ang)
    if args.pure_command_prob is not None:
        env_cfg['pure_command_prob'] = args.pure_command_prob
    if os.path.exists(log_dir):
        shutil.rmtree(log_dir)
    os.makedirs(log_dir, exist_ok=True)
    env = Go2(num_envs=args.num_envs, env_cfg=env_cfg, obs_cfg=obs_cfg, reward_cfg=reward_cfg,
              command_cfg=command_cfg, show_viewer=False, eval=False, debug=args.debug)
    runner = OnPolicyRunner(env, get_train_cfg(args), log_dir, device='cuda:0')
    if args.init_from:
        import glob as _g
        name, _, ck = args.init_from.partition(':')   # 'exp' (latest ckpt) or 'exp:123'
        if ck:
            c = [f'logs/{name}/model_{ck}.pt'] if os.path.exists(f'logs/{name}/model_{ck}.pt') else []
        else:
            c = sorted(_g.glob(f'logs/{name}/model_*.pt'), key=lambda x: int(x.split('_')[-1].split('.')[0]))
        if c:
            runner.load(c[-1], load_optimizer=False)   # warm-start policy only (fresh optimizer)
            print(f'[warm-start] loaded policy from {c[-1]}', flush=True)
        else:
            print(f'[warm-start] WARNING: no ckpt for {args.init_from}', flush=True)
    pickle.dump([env_cfg, obs_cfg, reward_cfg, command_cfg], open(f'{log_dir}/cfgs.pkl', 'wb'))
    runner.learn(num_learning_iterations=args.max_iterations, init_at_random_ep_len=True)


if __name__ == '__main__':
    main()
