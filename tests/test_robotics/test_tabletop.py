"""The optional 400-task catalog uses the existing Harbor/slime data path."""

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
        print("SKIP: optional robotics runtime required")
        raise SystemExit(0)
    raise SystemExit(pytest.main([__file__, "-v"]))

if sys.version_info < (3, 11):
    pytest.skip("robot-rollout requires Python >= 3.11", allow_module_level=True)
pytest.importorskip("robot_rollout")

import json


from examples.robotics.config import load_experiment
from examples.robotics.task import HarborTask
from robot_rollout.engines import EngineConfig
from robot_rollout.tabletop import DRIVER
from robot_rollout.tabletop_cli import export_slime


@pytest.fixture(scope="module")
def tabletop_packages(tmp_path_factory):
    return export_slime(tmp_path_factory.mktemp("tabletop-packages"))


def test_all_catalog_packages_are_valid_training_dataset_references(tabletop_packages):
    result = tabletop_packages
    cfg = load_experiment(result["experiment"])
    rows = [json.loads(line) for line in Path(result["dataset"]).read_text().splitlines()]
    assert len(cfg.tasks) == len(rows) == 400
    for path, row in zip(cfg.tasks, rows, strict=True):
        task = HarborTask.load(path)
        assert task.row() == row
        engine = EngineConfig.model_validate(task.robot.model_dump())
        assert engine.driver == DRIVER
        assert engine.task == task.name
        assert engine.seed == 17
        assert "robot_rollout.tabletop_cli verify --task " + engine.task in (task.path / "tests/test.sh").read_text()
    assert set(cfg.agents) == {"cc", "dsh", "codex"}
    assert set(cfg.profiles) == {"intuitive", "expert"}
    assert cfg.runtime.dsh.tools_mode == "ptc"


@pytest.mark.parametrize("agent", ["cc", "dsh", "codex"])
@pytest.mark.parametrize("profile", ["intuitive", "expert"])
def test_tabletop_docker_harness_and_private_verifier(tmp_path, tabletop_packages, agent, profile):
    """No paid models: real CLI/MCP/physics, unrelated motion must earn zero."""
    import os

    if os.environ.get("ROBOT_DOCKER_ACCEPTANCE") != "1":
        pytest.skip("Opt-in Docker/CLI/physics")
    import asyncio

    from examples.robotics.config import Experiment
    from examples.robotics.runner import run_episode
    from robot_rollout.devices.selftest import FixtureAPI, image_count

    from tests.test_robotics.test_docker_acceptance import objects

    class TaskAPI(FixtureAPI):
        def choose(self, body, responses=False):
            self.requests.append(body)
            index = len(self.requests) - 1
            if index >= 2:
                return None, None, None, index
            if index == 0:
                name, args = "observe", {}
            else:
                observation = [o for o in objects(body) if "robot_card" in o and "observation_id" in o][-1]
                name, args = "move_to", {
                    "observation_id": observation["observation_id"],
                    "command_id": "tabletop-negative",
                    "note": "unrelated free-space motion",
                    "frame": "base",
                    "translation_m": [0, 0, 0.025],
                    "rotation_delta_rad": [0, 0, 0.05],
                }
                if profile == "expert":
                    args = {
                        "mode": "control",
                        "max_physical_commands": 1,
                        "timeout_sec": 60,
                        "code": "from pathlib import Path\n"
                        "assert not list(Path('/runtime').glob('lib/python*/site-packages/robot_rollout/data/tabletop400/catalog.json'))\n"
                        "depth = artifacts.load(observation['artifacts'][0]['depth']['artifact_id'])\n"
                        "assert np.isfinite(depth).all()\n" + f"result = robot.call('move_to', {args!r})",
                    }
                    name = "run_python"
            names = []
            for tool in body.get("tools", []):
                if tool.get("type") == "namespace":
                    names.extend((t["name"], tool["name"]) for t in tool["tools"])
                else:
                    names.append((tool.get("name") or tool.get("function", {}).get("name"), None))
            if ("run_code", None) in names:
                return (
                    "run_code",
                    None,
                    {
                        "description": "Call the published robot tool",
                        "code": f"const r = await tools.mcp__robot__{name}({json.dumps(args)}); return r.structuredContent;",
                    },
                    index,
                )
            actual, namespace = next((n, ns) for n, ns in names if n == name or n.endswith(("__" + name, "." + name)))
            return actual, namespace, args, index

    async def run():
        export = tabletop_packages
        task = HarborTask.load(Path(export["dataset"]).parent / "tasks/tabletop-fea8387a513c6356")
        async with TaskAPI() as api:
            cfg = Experiment(
                tasks=[str(task.path)],
                image=os.environ.get("ROBOT_TEST_IMAGE", "slime-robotics:0.4"),
                session_python=os.environ["ROBOT_SIM_PYTHON"],
                output_dir=str(tmp_path / "runs"),
                startup_timeout_sec=180,
                runtime={
                    "backend": {
                        "kind": "openai",
                        "wire_api": "chat",
                        "base_url": api.url,
                        "model": "protocol-fixture",
                        "api_key_env": None,
                    },
                    "run": {"timeout_sec": 180},
                    "claude": {"thinking_budget": 0, "compaction": {"enabled": False}},
                },
            )
            result = await run_episode(cfg, task, agent=agent, profile=profile)
            assert result["status"] == "completed", result
            assert result["reward"] == 0 and result["rewards"]["native_success"] == 0
            assert len(api.requests) == 3 and any(image_count(r) for r in api.requests)
            directory = Path(result["run_dir"])
            state = json.loads((directory / "robot/evaluator-state.json").read_text())
            assert state["physical_commands"] == 1 and state["pending_commands"] == []
            if output := os.environ.get("ROBOT_TABLETOP_REPORT_DIR"):
                path = Path(output) / f"harness-{agent}-{profile}.json"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(
                    json.dumps(
                        {
                            "agent": agent,
                            "profile": profile,
                            "status": result["status"],
                            "reward": result["reward"],
                            "physical_commands": 1,
                            "model_requests": len(api.requests),
                        },
                        indent=2,
                    )
                )

    asyncio.run(run())
