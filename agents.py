"""Decision makers. Every agent has the same three methods, so the harness loop does
not care what is deciding:

    start(task_text, images)        first observation
    act() -> (Action or None, info) one decision = one turn
    observe(action, text, images)   the harness's reply to that decision

ClaudeAgent    : a real VLM through the Anthropic Messages API (native tool use).
ScriptedOracle : NOT a model. It reads the simulator's ground truth to test that the
                 harness, physics and logging work. Its results are never compared
                 with a model's.
"""
import base64
import io
import math
import os
import sys
import time
from dataclasses import dataclass

import prompt
import sim


# The API key lives in a user environment variable with its own name. Not
# ANTHROPIC_API_KEY: Claude Code reads that one too, and could start billing its own
# conversation to this key.
KEY_VAR = "VLM_HARNESS_API_KEY"


def api_key():
    """The key for this project, or None to let the SDK look for its usual credentials.

    A program only sees environment variables that existed when it (or its parent) was
    started. So if the variable was set after this terminal or app was opened, we read it
    from where Windows keeps user variables (the registry key HKEY_CURRENT_USER, Environment).
    The key is never printed or logged."""
    key = os.environ.get(KEY_VAR)
    if not key and sys.platform == "win32":
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as k:
                key = winreg.QueryValueEx(k, KEY_VAR)[0]
        except OSError:              # not set
            key = None
    return key or None


@dataclass
class Action:
    name: str
    args: dict
    id: str = ""


def _png_block(img):
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                        "data": base64.standard_b64encode(buf.getvalue()).decode()}}


def image_blocks(images: dict):
    """Each image is preceded by its camera name, so the model knows which is which."""
    blocks = []
    for name, img in images.items():
        blocks.append({"type": "text", "text": f"{name}:"})
        blocks.append(_png_block(img))
    return blocks


# Per million tokens, from the claude-api reference used to build this (cached 2026-11-03).
# Used only for a cost estimate in the log; the bill is the source of truth.
# Haiku 5.5 has two rate cards: the higher one applies when a single request's prompt is
# over 100K tokens. Cache writes are 1.25x and cache reads 0.1x its input rate.
PRICES = {
    "claude-opus-5-5":   {"in": 4.0, "out": 20.0, "cache_write": 5.0, "cache_read": 0.20},
    "claude-sonnet-5-5": {"in": 2.0, "out": 10.0, "cache_write": 2.5, "cache_read": 0.10},
    "claude-haiku-5-5":  {"in": 0.10, "out": 0.50, "cache_write": 0.125, "cache_read": 0.01,
                          "over_100k": {"in": 0.50, "out": 2.50, "cache_write": 0.625, "cache_read": 0.05}},
}


class ClaudeAgent:
    kind = "real VLM via Anthropic API"

    def __init__(self, model="claude-opus-5-5", effort="low", depth_tool=False):
        import anthropic                     # imported here so the oracle runs without it
        self.client = anthropic.Anthropic(api_key=api_key())   # None -> SDK's own lookup
        self.model, self.effort = model, effort
        # Fixed for the whole episode, so the cached prefix never changes.
        self.system, self.tools = prompt.build(depth_tool)
        self.messages = []                   # append-only conversation history
        self.pending = None                  # content of the next user message

    def start(self, task_text, images):
        self.pending = [{"type": "text", "text": task_text}] + image_blocks(images)

    def act(self):
        self.messages.append({"role": "user", "content": self.pending})
        t0 = time.time()
        resp = self.client.messages.create(
            model=self.model,
            max_tokens=16000,
            system=self.system,
            tools=self.tools,
            # One action per turn, like their turn-based loop. Forcing a tool call
            # (tool_choice any/tool) is not allowed on this model, so we use auto and
            # re-prompt when no tool comes back.
            tool_choice={"type": "auto", "disable_parallel_tool_use": True},
            # Thinking can't be turned off on Opus 5.5; effort is the depth control.
            # Pantograph ran at low reasoning effort. "summarized" lets us read the
            # model's reasoning afterwards for failure analysis.
            thinking={"type": "adaptive", "display": "summarized"},
            output_config={"effort": self.effort},
            # The history only grows (images included), so cache the prefix.
            cache_control={"type": "ephemeral"},
            messages=self.messages,
        )
        latency = time.time() - t0
        # Append the response exactly as returned (thinking blocks included):
        # the API requires them back unchanged on the next request.
        self.messages.append({"role": "assistant", "content": resp.content})

        u = resp.usage
        usage = {"input": u.input_tokens, "output": u.output_tokens,
                 "cache_read": u.cache_read_input_tokens or 0,
                 "cache_write": u.cache_creation_input_tokens or 0}
        info = {
            "stop_reason": resp.stop_reason,
            "latency_s": round(latency, 2),
            "usage": usage,
            "cost_usd": self._cost(usage),
            "text": [b.text for b in resp.content if b.type == "text"],
            "thinking_summary": [b.thinking for b in resp.content if b.type == "thinking" and b.thinking],
            "request_id": getattr(resp, "_request_id", None),
        }
        if resp.stop_reason == "refusal":
            info["refusal"] = str(resp.stop_details)
            return None, info
        tool = next((b for b in resp.content if b.type == "tool_use"), None)
        if tool is None:
            return None, info
        return Action(tool.name, dict(tool.input), tool.id), info

    def observe(self, action, text, images, is_error=False):
        content = [{"type": "text", "text": text}] + image_blocks(images)
        if action is None:                    # the model answered without a tool call
            self.pending = content
        else:
            self.pending = [{"type": "tool_result", "tool_use_id": action.id,
                             "content": content, "is_error": is_error}]

    def _cost(self, u):
        p = PRICES.get(self.model)
        if p is None:
            return None
        prompt_tokens = u["input"] + u["cache_read"] + u["cache_write"]
        if "over_100k" in p and prompt_tokens > 100_000:
            p = p["over_100k"]
        return round((u["input"] * p["in"] + u["output"] * p["out"]
                      + u["cache_write"] * p["cache_write"] + u["cache_read"] * p["cache_read"]) / 1e6, 4)


class ScriptedOracle:
    """Harness test only. Cheats by reading ground truth: pick up, carry, drop, done."""
    kind = "scripted oracle (reads ground truth; harness test only, not a model)"

    def __init__(self, world: sim.World):
        self.w = world

    def start(self, task_text, images):
        pass

    def observe(self, action, text, images, is_error=False):
        pass

    def _to_robot(self, dx, dy):
        a = math.radians(-self.w.yaw)
        return dx * math.cos(a) - dy * math.sin(a), dx * math.sin(a) + dy * math.cos(a)

    def act(self):
        t = sim.TASKS[self.w.task]
        obj, cont = self.w.objects[t["target"]], self.w.objects[t["container"]]
        hx, hy, hz = self.w.hand
        info = {"text": [], "usage": None}
        if sim.score(self.w)["success"]:
            return Action("done", {"summary": "The object is in the container."}), info
        if self.w.held != obj.name:
            goal, goal_z = (obj.x, obj.y), obj.z
            if self.w.held is None and not self.w.gripper_open:
                return Action("set_gripper", {"state": "open"}), info
        else:
            goal, goal_z = (cont.x, cont.y), cont.height + obj.size + 1.0
        dx, dy = goal[0] - hx, goal[1] - hy
        if math.hypot(dx, dy) > 0.5:
            if hz < 12:
                return Action("move_z", {"up_cm": 12 - hz}), info
            f, l = self._to_robot(dx, dy)
            return Action("move_hand", {"forward_cm": round(f, 1), "left_cm": round(l, 1)}), info
        if abs(hz - goal_z) > 0.5:
            return Action("move_z", {"up_cm": round(goal_z - hz, 1)}), info
        if self.w.held != obj.name:
            return Action("set_gripper", {"state": "closed"}), info
        return Action("set_gripper", {"state": "open"}), info
