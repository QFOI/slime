"""Exercise the actual training launcher without allocating a model or GPU."""

import importlib.util
import sys
from pathlib import Path

import pytest

NUM_GPUS = 0

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

if __name__ == "__main__":
    if sys.version_info < (3, 11) or importlib.util.find_spec("robot_rollout") is None:
        print("SKIP: robotics tests require Python >= 3.11 and the optional robot-rollout runtime")
        raise SystemExit(0)
    raise SystemExit(pytest.main([__file__, "-v"]))

if sys.version_info < (3, 11):
    pytest.skip("robot-rollout requires Python >= 3.11", allow_module_level=True)
pytest.importorskip("robot_rollout", reason="Install the optional robot-rollout runtime to test robotics")

import os
import shlex
import subprocess


@pytest.mark.parametrize("preset", ["qwen3.5-0.8B", "qwen3.5-4B", "qwen3.5-9B"])
def test_dry_run_preserves_overrides_without_saving_models(tmp_path, preset):
    output = tmp_path / "training output"
    checkpoint = str(tmp_path / "checkpoint with spaces")
    env = {key: value for key, value in os.environ.items() if not key.startswith("ROBOT_")}
    env.update(
        ROBOT_PYTHON=sys.executable,
        ROBOT_TRAIN_OUTPUT=str(output),
        ROBOT_MODEL_PRESET=preset,
    )
    result = subprocess.run(
        ["bash", "examples/robotics/train.sh", "--dry-run", "--entropy-coef", "0.001", "--load", checkpoint],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    command = shlex.split(result.stdout)
    assert command[-4:] == ["--entropy-coef", "0.001", "--load", checkpoint]
    assert "--dry-run" not in command
    assert command[command.index("--hf-checkpoint") + 1] == "/models/Qwen" + preset.removeprefix("qwen")
    assert not {"--save", "--save-interval", "--save-debug-rollout-data", "--save-debug-train-data"} & set(command)
    assert (output / "tasks.jsonl").is_file()
    assert not (output / "preflight.json").exists()


def test_preflight_does_not_require_optional_straw(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from examples.robotics import preflight

    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "model.safetensors").touch()
    monkeypatch.setattr(preflight.torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(preflight.importlib.util, "find_spec", lambda name: None if name == "straw" else object())
    monkeypatch.setattr(preflight.importlib.metadata, "version", lambda _: "test")
    monkeypatch.setattr(preflight.subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=0))
    report = preflight.inspect(REPO_ROOT / "examples/robotics/configs/training.yaml", tmp_path, 2)
    assert report["ready"], report["failures"]
