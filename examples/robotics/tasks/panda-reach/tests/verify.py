"""Recompute the task verdict from frozen host-owned physical evidence."""

import json
import os
from pathlib import Path

from robot_rollout.verification import verify_episode


def main(artifacts=Path("/artifacts"), output=Path("/logs/verifier"), profile=None):
    state = json.loads((artifacts / "evaluator-state.json").read_text())
    events = [json.loads(line) for line in (artifacts / "device-events.jsonl").read_text().splitlines()]
    profile = profile or os.environ["ROBOT_PROFILE"]
    if profile not in {"intuitive", "expert"}:
        raise ValueError("Unknown robot profile")
    verdict = verify_episode(state, events, task="reach_pose", require_depth=profile == "expert")
    output.mkdir(parents=True, exist_ok=True)
    (output / "verification.json").write_text(json.dumps(verdict, allow_nan=False, indent=2))
    (output / "reward.json").write_text(
        json.dumps(
            {
                "reward": verdict["reward"],
                "physical_success": int(verdict["physical_success"]),
                "depth_programs": verdict["depth_programs"],
                "hold_duration_sec": verdict["hold_duration_sec"],
            },
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
