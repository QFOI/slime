"""Codex tool images and IDs must survive both training and external evaluation."""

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

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer


from examples.robotics.responses import ResponsesGateway
from examples.robotics.vision import image_content
from robot_rollout.config import Backend
from robot_rollout.trace import Trace
from tests.test_robotics.test_training import image_uri

from slime.agent.adapters.responses import _translate_input


def history():
    return [
        {"role": "developer", "content": "robot"},
        {"role": "user", "content": "observe"},
        {"type": "function_call", "name": "observe", "namespace": "robot", "call_id": "c1", "arguments": "{}"},
        {
            "type": "function_call_output",
            "call_id": "c1",
            "output": [
                {"type": "input_text", "text": "measured"},
                {"type": "input_image", "image_url": image_uri("red")},
            ],
        },
    ]


def test_responses_preserves_tool_image_and_id():
    messages = _translate_input(history(), content_transform=image_content, preserve_call_ids=True)
    assert messages[-2]["tool_calls"][0]["id"] == "c1"
    assert messages[-1]["tool_call_id"] == "c1"
    assert messages[-1]["content"][1]["image"] == image_uri("red")


def test_responses_external_gateway_uses_original_tool_ids_images_and_limits(tmp_path):
    async def run():
        seen = []

        async def reply(request):
            body = await request.json()
            seen.append(body)
            assert body["messages"][-1]["tool_call_id"] == "c1"
            assert body["messages"][-1]["content"][1]["image_url"]["url"] == image_uri("red")
            assert body["messages"][-2]["tool_calls"][0]["function"]["arguments"] == "{}"
            return web.json_response(
                {
                    "id": "result",
                    "model": "test",
                    "choices": [{"message": {"role": "assistant", "content": "done"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 2},
                }
            )

        app = web.Application()
        app.router.add_post("/v1/chat/completions", reply)
        async with TestServer(app) as server:
            backend = Backend(kind="openai", base_url=str(server.make_url("/v1")), api_key_env=None)
            async with ResponsesGateway(
                backend, Trace(tmp_path / "trace.jsonl"), max_output=20, request_limit=1
            ) as gateway:
                async with aiohttp.ClientSession() as client:
                    for code in (200, 429):
                        async with client.post(
                            gateway.url + "/v1/responses",
                            json={"input": history(), "stream": True},
                            headers={"Authorization": "Bearer " + gateway.token},
                        ) as response:
                            assert response.status == code
                            raw = await response.text()
                            if code == 200:
                                assert "response.completed" in raw and "done" in raw
                    assert gateway.limit_reached
                    async with client.post(gateway.url + "/v1/responses", json={}) as response:
                        assert response.status == 401
        assert len(seen) == 1 and seen[0]["max_tokens"] == 20

    asyncio.run(run())
