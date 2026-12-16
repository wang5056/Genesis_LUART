"""
Teacher-student observation wrapper for the GAIT models, COMPLIANT-HINGE robot,
NO height command. = reward_wrapper_gait_ts but subclassing the hinge Go2 so the
5-segment / 4-hinge compliant limbs + per-env stiffness are kept.
  TEACHER 44-d / STUDENT 41-d (student blind to global velocity). Body height fixed
  per gait via command_cfg['height_range']=[h,h]; height removed from the obs here.
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
HF = os.path.normpath(os.path.join(HERE, '..', 'height_files'))        # utils.py
for _p in (HF, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import torch
from locomotion_env_height_hinge import *                       # noqa: F401,F403
from reward_wrapper_height_hinge import Go2 as _Go2Hinge        # reward fns + hinge env

TEACHER_DIM = 44
STUDENT_DIM = 41


class Go2(_Go2Hinge):
    def _build_student_noise(self):
        n = torch.zeros(STUDENT_DIM, device=self.device)
        on = self.obs_cfg['obs_noise']
        n[0:3] = on.get('ang_vel', 0.0)
        n[3:6] = on.get('gravity', 0.0)
        n[10:18] = on.get('dof_pos', 0.0)
        n[18:26] = on.get('dof_vel', 0.0)
        return n

    def compute_observations(self):
        teacher = torch.cat(
            [
                self.base_lin_vel * self.obs_scales['lin_vel'],                      # 3 (global vel)
                self.base_ang_vel * self.obs_scales['ang_vel'],                      # 3
                self.projected_gravity,                                              # 3
                self.commands[:, :3] * self.commands_scale[:3],                      # 3 (vx, vy, yaw)
                (self.dof_pos - self.default_dof_pos) * self.obs_scales['dof_pos'],  # 8
                self.dof_vel * self.obs_scales['dof_vel'],                           # 8
                self.actions,                                                        # 8
                self.last_actions,                                                   # 8
            ],
            dim=-1,
        )
        self.teacher_obs_buf = torch.clip(teacher, -100.0, 100.0)
        if self.num_privileged_obs is not None:
            self.privileged_obs_buf = self.teacher_obs_buf
        if self.num_single_obs == TEACHER_DIM:
            obs = teacher
        else:
            obs = teacher[:, 3:]
            if not self.eval:
                if not hasattr(self, '_student_noise'):
                    self._student_noise = self._build_student_noise()
                obs = obs + (torch.rand_like(obs) * 2.0 - 1.0) * self._student_noise
        obs = torch.clip(obs, -100.0, 100.0)
        self.obs_buf = obs
        self.obs_history_buf = torch.cat(
            [self.obs_history_buf[:, self.num_single_obs:], obs.detach()], dim=1
        )
