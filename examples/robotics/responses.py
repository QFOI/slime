"""External evaluation: the shared slime Responses wire over the CC/DSH gateway.

Training uses TrainingGateway directly. This evaluation-only bridge preserves
tool call IDs and images and supports the existing Anthropic/Chat/Gemini routes.
"""

import json

import aiohttp
from aiohttp import web
from robot_rollout.bridge import Gateway
from robot_rollout.codex_tools import restrict_tools

from slime.agent.adapters.responses import ResponsesAdapter, _translate_input, _translate_tools
from slime.agent.parsing import ParsedModelOutput

from .vision import image_content


def chat_content(value):
    content = image_content(value)
    if isinstance(content, str):
        return content
    return [{"type": "image_url", "image_url": {"url": p["image"]}} if p["type"] == "image" else p for p in content]


class ResponsesGateway:
    def __init__(self, backend, trace, *, max_output, request_limit, servers=("robot",)):
        self.gateway = Gateway(backend, trace, max_output=max_output, request_limit=request_limit)
        self.wire = ResponsesAdapter(tokenizer=None, sglang_url="unused")
        self.runner = None
        self.error = None
        self.servers = servers

    @property
    def token(self):
        return self.gateway.token

    @property
    def requests(self):
        return self.gateway.requests

    @property
    def limit_reached(self):
        return self.gateway.limit_reached

    async def __aenter__(self):
        await self.gateway.__aenter__()
        try:
            app = web.Application(client_max_size=64 * 1024**2)
            app.router.add_post("/v1/responses", self.reply)
            self.runner = web.AppRunner(app, access_log=None, handler_cancellation=True)
            await self.runner.setup()
            site = web.TCPSite(self.runner, "127.0.0.1", 0)
            await site.start()
            self.url = f"http://127.0.0.1:{self.runner.addresses[0][1]}"
        except BaseException:
            await self.__aexit__(None, None, None)
            raise
        return self

    async def __aexit__(self, *args):
        await self.gateway.__aexit__(*args)
        if self.runner:
            await self.runner.cleanup()

    async def reply(self, request):
        self.gateway.authorized(request)
        body = restrict_tools(await request.json(), self.servers)
        if body.get("previous_response_id") or body.get("store") is True:
            raise web.HTTPBadRequest(text="Send full input history with store=false")
        messages = _translate_input(
            body.get("input", []), body.get("instructions"), content_transform=chat_content, preserve_call_ids=True
        )
        for msg in messages:
            for call in msg.get("tool_calls", []):
                call["function"]["arguments"] = json.dumps(call["function"]["arguments"])
        tools = _translate_tools(body.get("tools"))
        payload = {
            "messages": messages,
            "tools": tools,
            "stream": False,
            "max_tokens": body.get("max_output_tokens", self.gateway.max_output),
        }
        async with aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=self.gateway.backend.request_timeout_sec)
        ) as client:
            async with client.post(
                self.gateway.url + "/v1/chat/completions",
                json=payload,
                headers={"Authorization": "Bearer " + self.token},
            ) as upstream:
                data = await upstream.json()
                if upstream.status != 200:
                    return web.json_response(data, status=upstream.status)
        choice = data["choices"][0]
        parsed = ParsedModelOutput(
            "",
            choice["message"].get("content") or "",
            [
                {"name": c["function"]["name"], "input": json.loads(c["function"]["arguments"])}
                for c in choice["message"].get("tool_calls", [])
            ],
        )
        allowed = {t["function"]["name"] for t in tools or []}
        if any(call["name"] not in allowed for call in parsed.tool_uses):
            raise web.HTTPBadGateway(text="Model returned a tool outside the robot MCP contract")
        reply = self.wire._build_reply(parsed, choice["finish_reason"], messages, tools)
        usage = data.get("usage", {})
        return await self.wire._respond(
            request,
            body,
            reply,
            usage.get("prompt_tokens", 0),
            usage.get("completion_tokens", 0),
            body.get("stream", False),
        )
