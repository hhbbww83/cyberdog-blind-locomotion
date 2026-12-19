"""Left-right (sagittal-plane) mirror of the blind actor observation and actions.

Reflecting the world through the robot's x-z plane (y -> -y) maps a valid
state of a left-right symmetric quadruped onto another valid state:

* legs swap sides: FL <-> FR, RL <-> RR;
* hip abduction angles change sign, thigh and knee angles do not;
* angular velocity is a pseudovector: (wx, wy, wz) -> (-wx, wy, -wz);
* projected gravity (gx, gy, gz) -> (gx, -gy, gz);
* command (vx, vy, wz) -> (vx, -vy, -wz).

The actor frame layout is the one built by LeggedRobot.compute_observations:
    ang_vel(3), projected_gravity(3), commands(3), dof_pos(n), dof_vel(n), actions(n)
stacked frame_stack times.  Mirroring is applied frame by frame, so the stack
order does not matter.
"""

import torch

_SIDE_SWAP = {"FL": "FR", "FR": "FL", "RL": "RR", "RR": "RL"}
# ang_vel, projected_gravity, commands
_BASE_SIGN = (-1.0, 1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, -1.0)


def joint_mirror(dof_names):
    """(partner index, sign) per joint, from names such as 'FL_hip_joint'."""
    names = list(dof_names)
    index = {name: i for i, name in enumerate(names)}
    partner, sign = [], []
    for name in names:
        prefix = name[:2]
        if prefix not in _SIDE_SWAP:
            raise ValueError(f"cannot mirror joint '{name}': expected an FL/FR/RL/RR prefix")
        mirrored = _SIDE_SWAP[prefix] + name[2:]
        if mirrored not in index:
            raise ValueError(f"joint '{name}' has no mirror partner '{mirrored}'")
        partner.append(index[mirrored])
        sign.append(-1.0 if "hip" in name else 1.0)
    return partner, sign


class ProprioceptiveMirror:
    """Mirror for the stacked 45-D blind actor observation and 12-D actions."""

    def __init__(self, dof_names, frame_stack, num_single_obs, device="cpu"):
        partner, sign = joint_mirror(dof_names)
        n = len(partner)
        expected = len(_BASE_SIGN) + 3 * n
        if int(num_single_obs) != expected:
            raise ValueError(
                f"actor frame has {num_single_obs} entries; the mirror expects "
                f"ang_vel(3)+gravity(3)+commands(3)+3x{n} joints = {expected}"
            )
        obs_index, obs_sign = [], []
        for frame in range(int(frame_stack)):
            offset = frame * expected
            obs_index += [offset + i for i in range(len(_BASE_SIGN))]
            obs_sign += list(_BASE_SIGN)
            for block in range(3):          # dof_pos, dof_vel, actions
                start = offset + len(_BASE_SIGN) + block * n
                obs_index += [start + p for p in partner]
                obs_sign += sign
        self.num_obs = int(frame_stack) * expected
        self.obs_index = torch.tensor(obs_index, dtype=torch.long, device=device)
        self.obs_sign = torch.tensor(obs_sign, dtype=torch.float, device=device)
        self.action_index = torch.tensor(partner, dtype=torch.long, device=device)
        self.action_sign = torch.tensor(sign, dtype=torch.float, device=device)

    def obs(self, observations):
        return observations[..., self.obs_index] * self.obs_sign

    def actions(self, actions):
        return actions[..., self.action_index] * self.action_sign
