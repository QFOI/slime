"""Experiment configuration stays separate from Harbor task data."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from robot_rollout.config import Config
from robot_rollout.engines import EngineConfig
from robot_rollout.profiles import configure_profile
from robot_rollout.profiles import tool_names as shared_tool_names


class Training(BaseModel):
    model_config = ConfigDict(extra="forbid")
    enabled: bool = False


class Experiment(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tasks: list[str] = Field(min_length=1)
    agents: list[Literal["cc", "dsh", "codex"]] = Field(default_factory=lambda: ["cc", "dsh"], min_length=1)
    engine: EngineConfig | None = None
    profiles: list[Literal["intuitive", "expert"]] = Field(
        default_factory=lambda: ["intuitive", "expert"], min_length=1
    )
    repeats: int = Field(default=1, gt=0)
    concurrency: int = Field(default=1, gt=0)
    image: str = "slime-robotics:0.4"
    session_python: str | None = None
    output_dir: str = "runs"
    startup_timeout_sec: float = Field(default=180, gt=0)
    max_model_requests: int = Field(default=60, gt=0)
    runtime: Config = Field(default_factory=Config)
    training: Training = Field(default_factory=Training)

    @model_validator(mode="after")
    def profile_boundary(self):
        if self.runtime.engine is not None:
            raise ValueError("Use the experiment-level engine, not runtime.engine")
        if self.engine and self.engine.kind == "real" and self.concurrency != 1:
            raise ValueError("A real engine requires concurrency=1; the station lease also guards workers")
        cc = self.runtime.claude
        if cc.extra_args or cc.settings or cc.plugin_dirs or cc.add_dirs:
            raise ValueError("Robot profiles own CLI tool/settings boundaries; use explicit supported config fields")
        if cc.multiagent.enabled or cc.multiagent.teams:
            raise ValueError("Robot profiles serialize physical control; multiagent must be disabled")
        if self.runtime.evaluation.cases or self.runtime.evaluation.cases_file or self.runtime.evaluation.catalog:
            raise ValueError("Use Harbor tasks, not a second robot-rollout case dataset")
        if "robot" in self.runtime.mcp_servers:
            raise ValueError("The robot MCP server is task-owned; use another name for custom expert tools")
        return self


def load_experiment(path: str | Path) -> Experiment:
    path = Path(path).expanduser().resolve()
    cfg = Experiment.model_validate(yaml.safe_load(path.read_text()))
    cfg.tasks = [str((path.parent / p).resolve()) for p in cfg.tasks]
    cfg.output_dir = str((path.parent / cfg.output_dir).resolve())
    if cfg.engine and cfg.engine.lease_path:
        cfg.engine.lease_path = str((path.parent / cfg.engine.lease_path).resolve())
    if cfg.session_python is not None:
        # Resolving the executable symlink would discard the virtualenv prefix.
        cfg.session_python = os.path.abspath(path.parent / Path(cfg.session_python).expanduser())
    prompt = cfg.runtime.prompt
    for field in ("user_file", "system_file", "append_file"):
        if value := getattr(prompt, field):
            setattr(prompt, field, str((path.parent / value).resolve()))
    for part in prompt.system_parts:
        if part.file:
            part.file = str((path.parent / part.file).resolve())
    return cfg


def tool_names(profile: str) -> list[str]:
    return ["mcp__robot__" + name for name in shared_tool_names(profile)]


def episode_config(experiment: Experiment, *, agent: str, profile: str, instruction: str, mcp: dict) -> Config:
    cfg = configure_profile(experiment.runtime, profile, mcp, instruction)
    cfg.agent = agent
    cfg.dsh.runtime_dir = "/opt/dsh"
    cfg.dsh.node = "/opt/node/bin/node"
    return cfg


def codex_options(cfg: Config) -> dict:
    settings = {
        "model_reasoning_effort": cfg.codex.reasoning_effort,
        "project_doc_max_bytes": 0,
        "web_search": "disabled",
        "features.shell_tool": False,
        "features.multi_agent": False,
        "features.apps": False,
        "features.hooks": True,
        "features.code_mode": False,
        "features.browser_use": False,
        "features.computer_use": False,
        "features.image_generation": False,
        "features.goals": False,
    }
    for name, spec in cfg.mcp_servers.items():
        item = {
            "required": True,
            "startup_timeout_sec": cfg.codex.startup_timeout_sec,
            "tool_timeout_sec": cfg.codex.tool_timeout_sec,
            "default_tools_approval_mode": "approve",
        }
        kind = spec.get("type", "stdio")
        if kind == "http":
            item.update(url=spec["url"], http_headers=spec.get("headers", {}))
        elif kind == "stdio":
            item.update({k: v for k, v in spec.items() if k != "type"})
        else:
            raise ValueError("Codex MCP supports stdio or Streamable HTTP")
        settings[f"mcp_servers.{name}"] = item
    return {
        "inherit_env_defaults": False,
        "settings": settings,
        "system_prompt": cfg.prompt.system,
        "context_window": cfg.codex.context_window,
        "compact_token_limit": cfg.codex.compact_token_limit,
        "max_compactions": cfg.codex.max_compactions,
        "args": ["--ephemeral"],
    }


def cc_options(cfg: Config) -> dict:
    cc = cfg.claude
    args = [
        "--tools",
        "",
        "--allowedTools",
        ",".join(cc.allowed_tools),
        "--disallowedTools",
        "Agent,Task,TeamCreate,TeamDelete,SendMessage",
        "--strict-mcp-config",
        "--mcp-config",
        "/workspace/.harness/mcp.json",
        "--setting-sources",
        "",
        "--settings",
        "/home/agent/.claude/settings.json",
        "--system-prompt-file",
        "/workspace/.harness/system.md",
        "--disable-slash-commands",
        "--no-session-persistence",
    ]
    for flag, value in (
        ("--max-turns", cc.max_turns),
        ("--max-budget-usd", cc.max_budget_usd),
        ("--effort", cc.effort),
    ):
        if value is not None:
            args.extend([flag, str(value)])
    env = {
        **cc.extra_env,
        "DISABLE_AUTOUPDATER": "1",
        "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1",
        "ENABLE_TOOL_SEARCH": "false",
        "ENABLE_CLAUDEAI_MCP_SERVERS": "false",
        "CLAUDE_CODE_EXPERIMENTAL_AGENT_TEAMS": "0",
        "CLAUDE_CODE_MAX_OUTPUT_TOKENS": str(cc.max_output_tokens),
        "CLAUDE_CODE_MAX_CONTEXT_TOKENS": str(cc.context_window),
        "CLAUDE_AUTOCOMPACT_PCT_OVERRIDE": str(cc.compaction.threshold_pct),
        "DISABLE_AUTO_COMPACT": "0" if cc.compaction.enabled else "1",
        "DISABLE_COMPACT": "0" if cc.compaction.enabled else "1",
    }
    if cc.thinking_budget is not None:
        env["MAX_THINKING_TOKENS"] = str(cc.thinking_budget)
    return {
        "args": args,
        "env": env,
        "max_compactions": cc.compaction.max_compactions,
        "settings": {"autoCompactEnabled": cc.compaction.enabled},
        "launch_flags": "--permission-mode dontAsk --output-format stream-json --include-partial-messages --include-hook-events --verbose",
    }
