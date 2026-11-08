"""Task scripts must use the same physical criteria and retain Harbor rewards."""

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
        print("SKIP: robotics verifier requires Python >= 3.11 and robot-rollout")
        raise SystemExit(0)
    raise SystemExit(pytest.main([__file__, "-v"]))

if sys.version_info < (3, 11):
    pytest.skip("robot-rollout requires Python >= 3.11", allow_module_level=True)
pytest.importorskip("robot_rollout", reason="Install the optional robot-rollout runtime")

import copy
import json
import runpy

from examples.robotics.task import read_reward


@pytest.mark.parametrize("task", ["reach_pose", "lift"])
@pytest.mark.parametrize("profile", ["intuitive", "expert"])
@pytest.mark.parametrize("physical_success", [True, False])
def test_task_script_accepts_measured_success_and_rejects_negative_control(tmp_path, task, profile, physical_success):
    pose = {"position_m": [0.4, 0, 0.2], "quaternion_wxyz": [1, 0, 0, 0]}
    sample = {
        "tcp_pose": pose,
        "tcp_linear_velocity_m_s": [0, 0, 0],
        "tcp_angular_velocity_rad_s": [0, 0, 0],
        "object": {
            "position_world_m": [0, 0, 0.9],
            "quaternion_wxyz": [1, 0, 0, 0],
            "half_size_m": [0.02, 0.02, 0.02],
            "linear_velocity_m_s": [0, 0, 0],
            "angular_velocity_rad_s": [0, 0, 0],
            "finger_normal_forces_n": [1, 1],
            "other_contact_force_n": 0,
        },
    }
    state = {
        "schema": "robot-physics/v2",
        "task": task,
        "reach_goal": copy.deepcopy(pose),
        "table_world_z_m": 0.8,
        "samples": [{**copy.deepcopy(sample), "simulation_sec": 1 + i * 0.05} for i in range(11)],
        "simulated_sec": 1.5,
        "physical_commands": 1,
        "pending_commands": [],
        "observation_id": "test:obs-2",
        "success": not physical_success,
    }
    if not physical_success:
        state["samples"][-1]["tcp_pose"]["position_m"][0] += 0.03
        state["samples"][-1]["object"]["finger_normal_forces_n"] = [0, 0]
    events = [
        {"event": "command_start", "data": {"receipt": {"command_id": "one"}}},
        {"event": "command_end", "data": {"command_id": "one", "status": "completed"}},
        {"event": "observation", "data": {"observation_id": state["observation_id"]}},
    ]
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    (artifacts / "evaluator-state.json").write_text(json.dumps(state))
    log = artifacts / "device-events.jsonl"
    log.write_text("\n".join(json.dumps(e) for e in events))
    folder = "panda-reach" if task == "reach_pose" else "panda-lift"
    script = REPO_ROOT / "examples/robotics/tasks" / folder / "tests/verify.py"
    verify = runpy.run_path(str(script))["main"]
    output = tmp_path / "output"
    verify(artifacts, output, profile)
    assert read_reward(output)["reward"] == int(physical_success and profile == "intuitive")
    events.append(
        {
            "event": "python_end",
            "data": {"status": "completed", "input_artifacts": [{"units": "m", "convention": "optical_z"}]},
        }
    )
    log.write_text("\n".join(json.dumps(e) for e in events))
    verify(artifacts, output, profile)
    assert read_reward(output)["reward"] == int(physical_success)
    detail = json.loads((output / "verification.json").read_text())
    assert detail["physical_success"] is physical_success
    state["task"] = "lift" if task == "reach_pose" else "reach_pose"
    (artifacts / "evaluator-state.json").write_text(json.dumps(state))
    with pytest.raises(ValueError, match="task"):
        verify(artifacts, output, profile)
