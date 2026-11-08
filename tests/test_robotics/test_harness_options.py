"""Per-episode harness settings must not leak across concurrent samples."""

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

import asyncio
import json
from unittest.mock import AsyncMock

from examples.robotics.harness import DeepSeekHarness
from robot_rollout.config import Config

from slime.agent.harness import HarnessContext


def test_codex_reuses_core_harness_and_keeps_episode_settings_isolated(monkeypatch):
    import base64
    import shlex
    import tomllib

    from examples.robotics.config import Experiment, codex_options, episode_config
    from slime.agent.harness import CodexHarness

    monkeypatch.setenv("SLIME_AGENT_CODEX_EXTRA_ARGS", "--enable shell_tool")
    monkeypatch.setenv("SLIME_AGENT_CODEX_CONTEXT_WINDOW", "999999")

    async def build(token):
        cfg = episode_config(
            Experiment(tasks=["x"]),
            agent="codex",
            profile="intuitive",
            instruction="reach",
            mcp={"type": "http", "url": "http://robot/mcp", "headers": {"Authorization": token}},
        )
        sb = AsyncMock()
        ctx = HarnessContext("/workspace", token, "http://model", options=codex_options(cfg))
        await CodexHarness().write_config(sb, ctx)
        command = next(c.args[0] for c in sb.exec.call_args_list if "base64 -d" in c.args[0])
        parts = shlex.split(command)
        settings = tomllib.loads(base64.b64decode(parts[parts.index("echo") + 1]).decode())
        assert settings["model_context_window"] == cfg.codex.context_window
        assert settings["features"]["shell_tool"] is False
        assert settings["model_providers"]["slime"]["base_url"] == "http://model/v1"
        assert settings["model_instructions_file"] == "/workspace/.harness/system.md"
        assert "Do not write or execute code" in sb.write_file.call_args_list[0].args[1]
        return settings

    async def run():
        first, second = await asyncio.gather(build("one"), build("two"))
        assert first["mcp_servers"]["robot"]["http_headers"]["Authorization"] == "one"
        assert second["mcp_servers"]["robot"]["http_headers"]["Authorization"] == "two"

    asyncio.run(run())


def test_dsh_model_registry_cannot_bypass_episode_gateway():
    cfg = Config(
        model="remote",
        models={"remote": {"kind": "anthropic", "base_url": "https://upstream.example", "model": "other"}},
    )
    sandbox = AsyncMock()
    ctx = HarnessContext(
        workdir="/workspace",
        session_id="own-token",
        adapter_url="http://own-gateway",
        model_label="chosen-model",
        options={"config": cfg.model_dump()},
    )
    asyncio.run(DeepSeekHarness().write_config(sandbox, ctx))
    # Reparse exactly as the child CLI does; registry resolution must stay off.
    saved = Config.model_validate(json.loads(sandbox.write_file.call_args.args[1]))
    assert saved.model is None and saved.models == {}
    assert saved.backend.base_url == "http://own-gateway/v1"
    assert saved.backend.kind == "openai" and saved.backend.model == "chosen-model"
    assert saved.backend.api_key_env == "SLIME_DSH_GATEWAY_TOKEN"
