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
