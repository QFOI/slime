"""Opt-in real Docker/CLI/MCP/MuJoCo/verifier chain with a deterministic model API."""

import importlib.util
import os
import sys
from pathlib import Path

import pytest

NUM_GPUS = 0

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

if __name__ == "__main__":
    if sys.version_info < (3, 11) or importlib.util.find_spec("robot_rollout") is None:
        print("SKIP: Docker robotics acceptance requires Python >= 3.11 and robot-rollout")
        raise SystemExit(0)
    raise SystemExit(pytest.main([__file__, "-v"]))

if sys.version_info < (3, 11):
    pytest.skip("robot-rollout requires Python >= 3.11", allow_module_level=True)
pytest.importorskip("robot_rollout", reason="Install the optional robot-rollout runtime")

import asyncio
import json

from examples.robotics.config import Experiment
from examples.robotics.runner import run_episode
from examples.robotics.sandbox import DockerSandbox
from examples.robotics.task import HarborTask
from robot_rollout.devices.selftest import FixtureAPI, image_count

from slime.agent.harness import CodexHarness, HarnessContext
from slime.agent.sandbox import ensure_agent_user

pytestmark = pytest.mark.skipif(
    os.environ.get("ROBOT_DOCKER_ACCEPTANCE") != "1", reason="Opt-in real Docker, CLIs and CPU physics"
)


def objects(value):
    if isinstance(value, dict):
        yield value
        for child in value.values():
            yield from objects(child)
    elif isinstance(value, list):
        for child in value:
            yield from objects(child)
    elif isinstance(value, str):
        for i, char in enumerate(value):
            if char == "{":
                try:
                    parsed, _ = json.JSONDecoder().raw_decode(value[i:])
                except ValueError:
                    continue
                yield from objects(parsed)
                break


class ReachAPI(FixtureAPI):
    def __init__(self, profile):
        super().__init__()
        self.profile = profile

    def choose(self, body, responses=False):
        from robot_rollout.robot_control import rotation

        self.requests.append(body)
        index = len(self.requests) - 1
        if index >= 2:
            return None, None, None, index
        if index == 0:
            name, args = "observe", {}
        else:
            observations = [obj for obj in objects(body) if "robot_card" in obj and "observation_id" in obj]
            observation = observations[-1]
            if self.profile == "expert":
                name, args = "run_python", {
                    "mode": "control",
                    "max_physical_commands": 1,
                    "timeout_sec": 60,
                    "code": "depth = artifacts.load(observation['artifacts'][0]['depth']['artifact_id'])\n"
                    "assert np.isfinite(depth).all()\n"
                    "result = robot.call('move_pose', observation_id=observation['observation_id'], "
                    "command_id='docker-reach', note='deterministic API acceptance', "
                    "target_pose_base=observation['task']['goal_tcp_pose'])",
                }
            else:
                target, pose = observation["task"]["goal_tcp_pose"], observation["state"]["tcp_pose"]
                name, args = "move_to", {
                    "observation_id": observation["observation_id"],
                    "command_id": "docker-reach",
                    "note": "deterministic API acceptance",
                    "frame": "base",
                    "translation_m": [a - b for a, b in zip(target["position_m"], pose["position_m"], strict=True)],
                    "rotation_delta_rad": (
                        rotation(target["quaternion_wxyz"]) * rotation(pose["quaternion_wxyz"]).inv()
                    )
                    .as_rotvec()
                    .tolist(),
                }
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


@pytest.mark.parametrize("agent", ["cc", "dsh", "codex"])
@pytest.mark.parametrize("profile", ["intuitive", "expert"])
def test_docker_agent_reaches_real_pose_then_independent_verifier_scores(tmp_path, agent, profile):
    async def run():
        async with ReachAPI(profile) as api:
            config = Experiment(
                image=os.environ.get("ROBOT_TEST_IMAGE", "slime-robotics:0.3"),
                session_python=os.environ["ROBOT_SIM_PYTHON"],
                tasks=["panda-reach"],
                output_dir=str(tmp_path),
                startup_timeout_sec=120,
                runtime={
                    "backend": {
                        "kind": "openai",
                        # Slime's ResponsesGateway translates the Codex wire to Chat.
                        "wire_api": "chat",
                        "base_url": api.url,
                        "model": "protocol-fixture",
                        "api_key_env": None,
                    },
                    "run": {"timeout_sec": 120},
                    "claude": {"thinking_budget": 0, "compaction": {"enabled": False}},
                },
            )
            task = HarborTask.load(REPO_ROOT / "examples/robotics/tasks/panda-reach")
            result = await run_episode(config, task, agent=agent, profile=profile)
            assert result["status"] == "completed" and result["reward"] == 1, result
            assert result["rewards"]["physical_success"] == 1
            assert len(api.requests) == 3 and any(image_count(r) for r in api.requests)
            detail = json.loads((Path(result["run_dir"]) / "logs/verifier/verification.json").read_text())
            assert detail["physical_success"] and detail["sample_count"] == 11

    asyncio.run(run())


def test_codex_prompt_and_compaction_hook_run_as_agent():
    async def run():
        async with DockerSandbox(os.environ.get("ROBOT_TEST_IMAGE", "slime-robotics:0.3"), network="none") as sb:
            await sb.exec("mkdir -p /workspace/.harness", check=True)
            await ensure_agent_user(sb, "/workspace")
            ctx = HarnessContext(
                "/workspace", "fixture", "http://127.0.0.1:1", options={"system_prompt": "Reach the goal."}
            )
            await CodexHarness().write_config(sb, ctx)
            assert await sb.read_file("/workspace/.harness/system.md", user="agent") == "Reach the goal."
            hooks = json.loads(await sb.read_file("/home/agent/.codex/hooks.json", user="agent"))
            command = hooks["hooks"]["PreCompact"][0]["hooks"][0]["command"]
            await sb.exec(
                "printf '%s' '{\"hook_event_name\":\"PreCompact\"}' | " + command,
                user="agent",
                check=True,
            )
            state = json.loads(await sb.read_file("/workspace/.harness/compaction.json", user="agent"))
            assert state == {"attempts": 1, "count": 0, "limit_reached": False}

    asyncio.run(run())
