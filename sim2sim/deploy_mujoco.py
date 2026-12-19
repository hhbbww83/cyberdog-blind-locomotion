"""CyberDog blind locomotion in MuJoCo. Adapted from Unitree RL Gym."""
import argparse
import os
import select
import sys
import termios
import threading
from collections import deque
from contextlib import contextmanager, nullcontext
from itertools import count
from pathlib import Path
import time

import mujoco
import numpy as np
import onnxruntime as ort
import yaml

ROOT = Path(__file__).resolve().parents[1]
POLICIES = ROOT / "policies" / "cyberdog"


def quat_to_rotmat_wxyz(q):
    """MuJoCo freejoint quaternion is (w, x, y, z)"""
    w, x, y, z = q
    R = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w),     2 * (x * z + y * w)],
            [2 * (x * y + z * w),     1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w),     2 * (y * z + x * w),     1 - 2 * (x * x + y * y)]
        ],
        dtype=np.float32,
    )
    return R


def world_to_body_vec(quat_wxyz, v_world):
    """Rotate world-frame vector into body frame: v_body = R^T * v_world"""
    R = quat_to_rotmat_wxyz(quat_wxyz)
    return (R.T @ v_world).astype(np.float32)


def get_projected_gravity(quat_wxyz):
    """
    Match IsaacGym:
      projected_gravity = quat_rotate_inverse(base_quat, gravity_vec)
    gravity_vec for z-up: [0, 0, -1]
    """
    g_world = np.array([0.0, 0.0, -1.0], dtype=np.float32)
    return world_to_body_vec(quat_wxyz, g_world)


def pd_control(target_q, q, kp, target_dq, dq, kd):
    """PD torque: tau = (target_q - q) * kp + (target_dq - dq) * kd"""
    return (target_q - q) * kp + (target_dq - dq) * kd

def _build_joint_name_maps(m: mujoco.MjModel, isaac_joint_names):
    """
    Build robust mappings between:
      - Isaac joint order: isaac_joint_names
      - Actuator order: m.actuator_trnid list order
    Returns:
      qposadr_i, dofadr_i:
        arrays to index d.qpos/d.qvel to get joint states in ISAAC order
      A2I:
        actuator-index -> isaac-index (len=nu)
      I2A:
        isaac-index -> actuator-index (len=nu)
      act_joint_names:
        list of joint names in actuator order
    """
    # Isaac-order joint qpos/qvel indices
    qposadr_i = []
    dofadr_i = []
    for n in isaac_joint_names:
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
        if jid < 0:
            raise RuntimeError(f"Joint name not found in model: {n}")
        qposadr_i.append(int(m.jnt_qposadr[jid]))
        dofadr_i.append(int(m.jnt_dofadr[jid]))

    qposadr_i = np.array(qposadr_i, dtype=np.int32)
    dofadr_i = np.array(dofadr_i, dtype=np.int32)

    # Actuator-order joint names
    act_joint_names = []
    for a in range(m.nu):
        jid = int(m.actuator_trnid[a, 0])
        jname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, jid)
        if jname is None:
            raise RuntimeError(f"Actuator {a} has no joint name (unexpected). jid={jid}")
        act_joint_names.append(jname)

    # Map joint name -> actuator index (assume 1 motor per joint)
    act_name_to_idx = {jn: i for i, jn in enumerate(act_joint_names)}

    # Isaac index -> actuator index
    I2A = []
    for n in isaac_joint_names:
        if n not in act_name_to_idx:
            raise RuntimeError(f"Joint {n} not driven by any actuator (cannot map to ctrl).")
        I2A.append(act_name_to_idx[n])
    I2A = np.array(I2A, dtype=np.int32)

    # Actuator index -> Isaac index (inverse)
    A2I = np.empty((m.nu,), dtype=np.int32)
    for i_idx, a_idx in enumerate(I2A):
        A2I[a_idx] = i_idx

    return qposadr_i, dofadr_i, A2I, I2A, act_joint_names


CONFIGS = Path(__file__).resolve().parent / "configs"
PROFILES = {"flat": "cyberdog_flat.yaml", "rough": "cyberdog_rough_4.yaml"}

MOVES = {
    "u": (1, 0, 1), "i": (1, 0, 0), "o": (1, 0, -1),
    "j": (0, 0, 1), "k": (0, 0, 0), "l": (0, 0, -1),
    "m": (-1, 0, -1), ",": (-1, 0, 0), ".": (-1, 0, 1),
    "U": (1, 1, 0), "I": (1, 0, 0), "O": (1, -1, 0),
    "J": (0, 1, 0), "K": (0, 0, 0), "L": (0, -1, 0),
    "M": (-1, 1, 0), "<": (-1, 0, 0), ">": (-1, -1, 0),
}
SPEEDS = {"q": (1, 1), "z": (-1, -1), "w": (1, 0),
          "x": (-1, 0), "e": (0, 1), "c": (0, -1)}


class KeyboardController:
    """Latched terminal commands, following the local Unitree teleop bindings."""

    def __init__(self, limits):
        self.limits = np.asarray(limits, dtype=float)
        self.speed = np.array([0.1, 0.1])
        self.direction = MOVES["k"]

    def poll(self, fd):
        reset = False
        while select.select([fd], [], [], 0)[0]:
            raw = os.read(fd, 1)
            if not raw or raw in (b"\x03", b"\x1b"):
                raise KeyboardInterrupt
            key = chr(raw[0])
            if key in SPEEDS:
                self.speed = np.clip(np.round(self.speed + np.array(SPEEDS[key]) * 0.1, 1),
                                     0, [max(self.limits[:2]), self.limits[2]])
            else:
                self.direction = MOVES.get(key, MOVES["k"])
                reset |= key in ("r", "R")
        linear, angular = self.speed
        cmd = np.clip(np.array(self.direction) * [linear, linear, angular],
                      -self.limits, self.limits)
        print(f"\r[CMD] vx: {cmd[0]: .2f} | vy: {cmd[1]: .2f} | yaw: {cmd[2]: .2f}"
              f" | linear: {linear:.2f} | angular: {angular:.2f}", end="", flush=True)
        return cmd, reset


@contextmanager
def keyboard_window(model, data, limits):
    from mujoco.viewer import launch_passive

    if not sys.stdin.isatty():
        raise SystemExit("Run this command in an interactive terminal.")
    fd = sys.stdin.fileno()
    original = termios.tcgetattr(fd)
    settings = termios.tcgetattr(fd)
    settings[3] &= ~(termios.ICANON | termios.ECHO)
    settings[6][termios.VMIN] = 1
    settings[6][termios.VTIME] = 0
    keyboard = KeyboardController(limits)
    prior_threads = set(threading.enumerate())
    viewer = launch_passive(model, data)
    workers = set(threading.enumerate()) - prior_threads
    try:
        print("""
Click this terminal to drive. Commands persist after key release.
   u i o       U I O        q/z  both speeds +/- 0.1
   j k l       J K L        w/x  linear speed
   m , .       M < >        e/c  angular speed
   turns       strafe       k or Space: stop   r: reset   Esc/Ctrl+C: quit
""")
        try:
            termios.tcsetattr(fd, termios.TCSANOW, settings)

            def tick():
                if not viewer.is_running():
                    return None
                viewer.sync()
                return keyboard.poll(fd)

            yield tick
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, original)
            print()
    finally:
        # MuJoCo 3.2.3 requests shutdown asynchronously. Let the render
        # thread finish before Python tears down GLFW.
        viewer.close()
        for worker in workers:
            if worker.daemon:
                worker.join(timeout=3)


def simulate(task, seconds=None, velocity=None):
    config = Path(PROFILES.get(task, task))
    if not config.is_absolute() and config.parent == Path("."):
        config = CONFIGS / config
    profile = yaml.safe_load(config.read_text())
    task = profile["policy"]
    if task not in PROFILES:
        raise ValueError("Expected flat or rough policy")
    cfg = yaml.safe_load((POLICIES / task / "config.yaml").read_text())["cyberdog/" + task]
    base = yaml.safe_load((POLICIES / "base.yaml").read_text())["cyberdog"]
    model = mujoco.MjModel.from_xml_path(str(ROOT / "assets" / profile["scene"]))
    model.opt.timestep = base["dt"]
    data = mujoco.MjData(model)
    qidx, vidx, a2i, _, _ = _build_joint_name_maps(model, base["joint_names"])
    if a2i.tolist() != cfg["policy_joint_mapping"]:
        raise ValueError("Unexpected motor order")
    default = np.asarray(cfg["default_dof_pos"])
    data.qpos[:3] = [0, 0, 0.32]
    data.qpos[qidx] = default
    mujoco.mj_forward(model, data)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(POLICIES / task / cfg["model_name"]),
                                   options, providers=["CPUExecutionProvider"])
    history = deque(maxlen=5)
    action = np.zeros(12)
    step = base["decimation"]
    initial = data.qpos.copy()
    window = keyboard_window(model, data, profile["max_cmd"]) if seconds is None else nullcontext()
    steps = count() if seconds is None else range(round(seconds / model.opt.timestep))
    with window as tick:
        deadline = time.monotonic()
        for i in steps:
            if tick and i % step == 0:
                result = tick()
                if result is None:
                    break
                velocity, restart = result
                if restart:
                    mujoco.mj_resetData(model, data)
                    data.qpos[:] = initial
                    mujoco.mj_forward(model, data)
                    history.clear()
                    action = np.zeros(12)
                    velocity = np.zeros(3)
            q, dq = data.qpos[qidx], data.qvel[vidx]
            if i % step == 0:
                gravity = get_projected_gravity(data.qpos[3:7])
                frame = np.concatenate([
                    data.qvel[3:6] * cfg["ang_vel_scale"], gravity,
                    np.asarray(velocity) * cfg["commands_scale"],
                    (q - default) * cfg["dof_pos_scale"], dq * cfg["dof_vel_scale"], action
                ]).astype(np.float32)
                frame = np.clip(frame, -cfg["clip_obs"], cfg["clip_obs"])
                history.extend([frame] * (1 if history else 5))
                obs = np.concatenate(history)[None, :]
                action = session.run(None, {session.get_inputs()[0].name: obs})[0][0]
                if action.shape != (12,) or not np.isfinite(action).all():
                    raise ValueError("Invalid model output")
                action = np.clip(action, cfg["clip_actions_lower"], cfg["clip_actions_upper"])
                target = default + action * cfg["action_scale"]
            tau = pd_control(target, q, cfg["rl_kp"], 0, dq, cfg["rl_kd"])
            data.ctrl[:] = np.clip(tau[a2i], *model.actuator_ctrlrange.T)
            mujoco.mj_step(model, data)
            if tick and (i + 1) % step == 0:
                deadline = max(deadline + step * model.opt.timestep, time.monotonic())
                time.sleep(max(0, deadline - time.monotonic()))
    print(f"{task}: t={data.time:.2f}s, xyz={data.qpos[:3].round(3)}")
    return data.qpos.copy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config_file", help="Sim2Sim YAML filename or path, or flat/rough")
    args = parser.parse_args()
    try:
        simulate(args.config_file)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
