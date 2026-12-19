"""Offline acceptance checks. Never invokes the hardware mode."""
import argparse
from collections import deque
import hashlib
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

import numpy as np
import onnxruntime as ort
import yaml

from sim2sim.deploy_mujoco import ROOT, POLICIES, simulate


def check_profile(task, binary):
    folder = POLICIES / task
    cfg = yaml.safe_load((folder / "config.yaml").read_text())["cyberdog/" + task]
    path = folder / cfg["model_name"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == cfg["model_sha256"]
    assert cfg["observations_history"] == [4, 3, 2, 1, 0]
    assert cfg["policy_joint_sign"] == cfg["obs_joint_sign"] == [1, -1, -1] * 4
    assert cfg["policy_joint_mapping"] == cfg["obs_joint_mapping"] == [3,4,5,0,1,2,9,10,11,6,7,8]
    assert cfg["action_scale"] == [0.125, 0.25, 0.25] * 4
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    action = np.zeros(12)
    history = deque(maxlen=5)
    expected = []
    for i in range(6):
        frame = np.r_[np.zeros(5), -1., i * 0.2, -0.1, 0.025, np.zeros(24), action]
        history.extend([frame] * (1 if history else 5))
        obs = np.concatenate(history).astype(np.float32)[None, :]
        assert obs.shape == (1, 225)
        output = session.run(None, {session.get_inputs()[0].name: obs})[0]
        assert output.shape == (1, 12) and np.isfinite(output).all()
        action = np.clip(output[0], -6, 6)
        expected.append(action)
    if binary:
        out = subprocess.check_output([str(binary.resolve()), "--check", task], text=True)
        actual = np.array([[float(a) for a in line.split()[1:]] for line in out.splitlines()
                           if line.startswith("ACTION ")])
        np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-4)
        print(task, "six-frame max absolute error", np.max(np.abs(actual - expected)))
    pose = simulate(task, 3, [0.4, 0, 0])
    assert np.isfinite(pose).all() and pose[2] > 0.17 and pose[0] > 0.2, pose


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path, help="Path to the built CyberDog check executable")
    args = parser.parse_args()
    urdf = ROOT / "assets/urdf/cyberdog.urdf"
    tree = ET.parse(urdf)
    for mesh in tree.iter("mesh"):
        assert (urdf.parent / mesh.get("filename")).is_file()
    names = {j.get("name") for j in tree.iter("joint") if j.get("type") == "revolute"}
    base = yaml.safe_load((POLICIES / "base.yaml").read_text())["cyberdog"]
    assert len(names) == 12 and names == set(base["joint_names"])
    for name in ("rough", "flat"):
        check_profile(name, args.binary)
