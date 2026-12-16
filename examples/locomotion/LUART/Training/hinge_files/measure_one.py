"""Measure command tracking for ONE hinge-sweep student (isolated process, so a Genesis
hang/leak can't cascade across models). Writes sweep_meas/{gait}_{tag}.json.
Usage: python measure_one.py --gait walking --tag h4"""
import os, sys, json, glob, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import genesis as gs
from gait_sim2sim import make_env, load_actor, drive

FB = [0.5, 0.75, 1.0, -0.5, -0.75, -1.0]
TURN = [0.25, 0.375, 0.5, -0.25, -0.375, -0.5]

ap = argparse.ArgumentParser()
ap.add_argument('--gait', required=True)
ap.add_argument('--tag', required=True)
a = ap.parse_args()
exp = f'{a.gait}_hinge_{a.tag}_student'
os.makedirs('sweep_meas', exist_ok=True)
out = f'sweep_meas/{a.gait}_{a.tag}.json'
if os.path.exists(out):
    print(f'[skip] {out} exists', flush=True); sys.exit(0)
if not glob.glob(f'logs/{exp}/model_*.pt'):
    print(f'[skip] {exp} not found', flush=True); sys.exit(0)

gs.init(backend=gs.gpu, logging_level='warning')
env, cfgs = make_env(exp)
h = float(cfgs[2].get('base_height_target', 0.18))
actor, _ = load_actor(exp, env.num_obs, env.num_actions)
d = {'fb': {}, 'turn': {}}
for c in FB:
    _, r = drive(env, actor, 'vx', c, h); d['fb'][f'{c}'] = r
for c in TURN:
    _, r = drive(env, actor, 'yaw', c, h); d['turn'][f'{c}'] = r
json.dump({'gait': a.gait, 'tag': a.tag, 'data': d}, open(out, 'w'), indent=2)
print(f'  {a.gait} {a.tag}: fb(+1.0)={d["fb"]["1.0"]:+.3f}  turn(+0.5)={d["turn"]["0.5"]:+.3f}  -> {out}', flush=True)
