"""Harbor, profile and reward boundaries; no model credentials or simulator."""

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

import json
import shutil


from examples.robotics.config import Experiment, cc_options, episode_config, load_experiment
from examples.robotics.task import HarborTask, read_reward

ROOT = Path(__file__).resolve().parents[2] / "examples/robotics"


@pytest.fixture
def task_dir(tmp_path):
    return Path(shutil.copytree(ROOT / "tasks/panda-reach", tmp_path / "task"))


def test_harbor_is_the_only_task_source(task_dir):
    task = HarborTask.load(task_dir)
    row = task.row()
    assert row["prompt"] == task.instruction
    assert set(row["metadata"]) == {"task_type", "task_path", "task_digest"}
    (task_dir / "tests/verify.py").write_text("# changed verifier\n")
    assert task.digest != HarborTask.load(task_dir).digest


def test_session_interpreter_resolves_relative_to_yaml(tmp_path):
    base = tmp_path / "base-python"
    base.touch()
    executable = tmp_path / "sim-venv/bin/python"
    executable.parent.mkdir(parents=True)
    executable.symlink_to(base)
    config = tmp_path / "training.yaml"
    config.write_text("tasks: [task]\nsession_python: sim-venv/bin/python\n")
    cfg = load_experiment(config)
    assert cfg.session_python == str(executable)
    assert Experiment(tasks=["task"]).session_python is None


def test_harbor_rejects_escaping_package(task_dir, tmp_path):
    (tmp_path / "secret").write_text("not part of the task")
    (task_dir / "environment/link").symlink_to(tmp_path / "secret")
    with pytest.raises(ValueError, match="symlinks"):
        HarborTask.load(task_dir)


def test_task_digest_ignores_local_generated_metadata(task_dir):
    before = HarborTask.load(task_dir).digest
    cache = task_dir / "tests/__pycache__"
    cache.mkdir(exist_ok=True)
    (cache / "verify.cpython-312.pyc").write_bytes(b"local interpreter cache")
    (task_dir / ".DS_Store").write_bytes(b"local Finder metadata")
    assert HarborTask.load(task_dir).digest == before


@pytest.mark.parametrize("value", [None, {}, {"reward": True}, {"reward": float("nan")}, {"reward": 2}])
def test_missing_or_invalid_reward_is_not_zero(tmp_path, value):
    if value is not None:
        (tmp_path / "reward.json").write_text(json.dumps(value))
    with pytest.raises(ValueError):
        read_reward(tmp_path)


def test_harbor_reward_formats(tmp_path):
    (tmp_path / "reward.txt").write_text("0.25\n")
    assert read_reward(tmp_path) == {"reward": 0.25}
    (tmp_path / "reward.json").write_text('{"reward": 1, "physical_success": 1}')
    assert read_reward(tmp_path) == {"reward": 1, "physical_success": 1}


@pytest.mark.parametrize("agent", ["cc", "dsh", "codex"])
@pytest.mark.parametrize("profile", ["intuitive", "expert"])
def test_profile_is_enforced_by_tools_and_prompt(agent, profile):
    experiment = load_experiment(ROOT / "configs/robotics.yaml")
    cfg = episode_config(
        experiment,
        agent=agent,
        profile=profile,
        instruction="test task",
        mcp={"type": "http", "url": "http://localhost:1/mcp"},
    )
    assert cfg.claude.tools == cfg.dsh.builtin_tools == []
    assert cfg.claude.multiagent.enabled is False
    assert cfg.dsh.tools_mode == experiment.runtime.dsh.tools_mode
    if profile == "intuitive":
        assert set(cfg.claude.allowed_tools) == {
            "mcp__robot__observe",
            "mcp__robot__move_to",
            "mcp__robot__gripper",
            "mcp__robot__get_robot_model",
            "mcp__robot__get_state",
        }
        assert "Do not use Python, shell" in cfg.prompt.system
    else:
        assert "mcp__robot__run_python" in cfg.claude.allowed_tools
        assert "RGB-D" in cfg.prompt.system
    options = cc_options(cfg)
    assert options["max_compactions"] == 2
    assert "--strict-mcp-config" in options["args"]
    assert options["args"][options["args"].index("--settings") + 1] == "/home/agent/.claude/settings.json"
    assert cfg.prompt.user.startswith("test task\n")


@pytest.mark.parametrize("profile", ["intuitive", "expert"])
@pytest.mark.parametrize("mode", ["native", "ptc", "both"])
def test_robot_profile_preserves_harness_tool_mode(profile, mode):
    experiment = Experiment(tasks=["x"], runtime={"dsh": {"tools_mode": mode}})
    cfg = episode_config(experiment, agent="dsh", profile=profile, instruction="task", mcp={})
    assert cfg.dsh.tools_mode == mode
    assert "mcp__robot__batch_actions" not in cfg.claude.allowed_tools


def test_extra_cli_flags_cannot_reenable_code_in_intuitive():
    with pytest.raises(ValueError, match="typed configuration|boundaries"):
        Experiment(tasks=["x"], runtime={"claude": {"extra_args": ["--tools", "Bash"]}})


def test_extra_environment_cannot_override_profile_controls():
    experiment = Experiment(
        tasks=["x"],
        runtime={
            "claude": {
                "compaction": {"enabled": False},
                "extra_env": {
                    "CLAUDE_CODE_EXPERIMENTAL_AGENT_TEAMS": "1",
                    "ENABLE_CLAUDEAI_MCP_SERVERS": "true",
                    "DISABLE_COMPACT": "0",
                    "USER_TOOL_OPTION": "custom",
                },
            }
        },
    )
    cfg = episode_config(experiment, agent="cc", profile="intuitive", instruction="task", mcp={})
    env = cc_options(cfg)["env"]
    assert env["CLAUDE_CODE_EXPERIMENTAL_AGENT_TEAMS"] == "0"
    assert env["ENABLE_CLAUDEAI_MCP_SERVERS"] == "false"
    assert env["DISABLE_COMPACT"] == "1"
    assert env["USER_TOOL_OPTION"] == "custom"


def test_custom_mcp_only_mounted_for_expert():
    cfg = Experiment(
        tasks=["x"],
        runtime={"tools": {"servers": {"depth_camera": {"type": "http", "url": "http://localhost:9000/mcp"}}}},
    )
    robot = {"type": "http", "url": "http://localhost:9001/mcp"}
    intuitive = episode_config(cfg, agent="cc", profile="intuitive", instruction="task", mcp=robot)
    expert = episode_config(cfg, agent="cc", profile="expert", instruction="task", mcp=robot)
    assert set(intuitive.mcp_servers) == {"robot"}
    assert set(expert.mcp_servers) == {"robot", "depth_camera"}
    assert "mcp__depth_camera__*" in expert.claude.allowed_tools


def test_official_harbor_accepts_task_packages():
    # Install Harbor's pinned source for this optional cross-framework check.
    task_module = pytest.importorskip("harbor.models.task.task")
    for path in (ROOT / "tasks").iterdir():
        official = task_module.Task(path)
        assert task_module.Task.is_valid_dir(path)
        assert official.instruction == HarborTask.load(path).instruction + "\n"
