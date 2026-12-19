"""Export an actor from a trusted local PPO checkpoint. No critic or training state."""
import argparse
import hashlib
from pathlib import Path
import re
import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn


def fnv64(data):
    value = 14695981039346656037
    for byte in data:
        value = ((value ^ byte) * 1099511628211) % (1 << 64)
    return f"{value:016x}"


def export(task, checkpoint):
    actor = nn.Sequential(nn.Linear(225, 512), nn.ELU(), nn.Linear(512, 256),
                          nn.ELU(), nn.Linear(256, 128), nn.ELU(), nn.Linear(128, 12))
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)["model_state_dict"]
    actor.load_state_dict({k[6:]: v for k, v in state.items() if k.startswith("actor.")})
    actor.eval()
    folder = Path(__file__).resolve().parents[1] / "policies" / "cyberdog" / task
    tmp = folder / "candidate.onnx"
    torch.onnx.export(actor, torch.zeros(1, 225), str(tmp), opset_version=13,
                      input_names=["obs"], output_names=["actions"])
    model = onnx.load(str(tmp))
    # This fixed MLP uses only Gemm and Elu, compatible with the board's IR 7 runtime.
    if any(node.op_type not in {"Gemm", "Elu"} for node in model.graph.node):
        raise ValueError("Unexpected actor graph")
    model.ir_version = 7
    onnx.checker.check_model(model)
    onnx.save(model, str(tmp))
    session = ort.InferenceSession(str(tmp), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(42)
    for _ in range(32):
        x = rng.standard_normal((1, 225)).astype(np.float32)
        y = session.run(None, {"obs": x})[0]
        np.testing.assert_allclose(y, actor(torch.from_numpy(x)).detach().numpy(),
                                   atol=1e-5, rtol=1e-5)
    data = tmp.read_bytes()
    config = folder / "config.yaml"
    text = config.read_text()
    for key, value in {
        "model_sha256": hashlib.sha256(data).hexdigest(),
        "model_fnv1a64": fnv64(data),
        "source_checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "policy_generation": task + "_" + checkpoint.stem,
    }.items():
        text, count = re.subn(rf"(?m)^  {key}: .*", f'  {key}: "{value}"', text)
        if count != 1:
            raise ValueError(key)
    tmp.replace(folder / "policy.onnx")
    config.write_text(text)
    print("Verified and exported", task, fnv64(data))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["flat", "rough"])
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    export(args.task, args.checkpoint)
