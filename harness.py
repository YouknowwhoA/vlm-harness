"""The harness loop: observation in, one tool call out, execute, report back, repeat.

What happens each turn:
  1. agent.act()         the model sees the history + latest images and picks ONE tool
  2. execute the tool    in the simulator, as far as is physically possible
  3. render cameras      fresh images are the only new observation
  4. agent.observe()     tool result text (+ WARNINGs) and the images go back

Stopping: the model calls done, or the turn budget / wall-clock budget runs out, or
the model refuses. There is NO success check inside the loop; the outcome is scored
from ground truth after the episode (sim.score), the way Pantograph graded rollouts
afterwards rather than in the loop.

Everything is logged per turn to runs/<run>/log.jsonl, with every image saved as PNG.
The ground-truth fields in the log are for analysis only; the model never sees them.
"""
import json
import math
import os
import time

import prompt
import render
import sim

TOOL_FUNCS = {
    "move_hand": lambda w, a: sim.move_hand(w, float(a["forward_cm"]), float(a["left_cm"])),
    "move_z": lambda w, a: sim.move_z(w, float(a["up_cm"])),
    "rotate_base": lambda w, a: sim.rotate_base(w, float(a["degrees"])),
    "set_gripper": lambda w, a: sim.set_gripper(w, a["state"]),
}


def _truth(w: sim.World):
    """Ground-truth snapshot for the log (never sent to the model)."""
    return {"hand": [round(v, 1) for v in w.hand], "yaw": round(w.yaw, 1),
            "gripper_open": w.gripper_open, "held": w.held,
            "objects": {n: [round(o.x, 1), round(o.y, 1), round(o.z, 1)] + (["LOST"] if o.lost else [])
                        for n, o in w.objects.items()}}


def measure_point(w: sim.World, args):
    """The optional depth tool. -> (result text, is_error, record for the log).
    The text gives an offset from the fingertips in the robot's frame and never says
    which object the pixel is on; that name goes to the log only."""
    cam, u, v = args["camera"], int(args["x"]), int(args["y"])
    rec = {"camera": cam, "x": u, "y": v, "hit": None}
    if not (0 <= u < render.W and 0 <= v < render.H):
        return f"Error: pixel ({u}, {v}) is outside the {render.W}x{render.H} image.", True, rec
    kind, P, name = render.locate(w, cam, u, v)
    rec["hit"] = name
    if kind == "robot":
        return "OK: that pixel shows the robot's own arm or gripper, not the scene.", False, rec
    if kind == "nothing":
        return "OK: there is no surface in range at that pixel (it is off the table).", False, rec
    rec["world"] = [round(c, 1) for c in P]
    dx, dy, a = P[0] - w.hand[0], P[1] - w.hand[1], math.radians(-w.yaw)   # world -> robot frame
    fwd, left = dx * math.cos(a) - dy * math.sin(a), dx * math.sin(a) + dy * math.cos(a)
    return (f"OK: the surface at pixel ({u}, {v}) of {cam} is, relative to the fingertips: "
            f"forward_cm {fwd:+.1f}, left_cm {left:+.1f}, up_cm {P[2] - w.hand[2]:+.1f}."), False, rec


def run_episode(task, seed, agent_factory, out_dir, max_turns=40, max_minutes=20, verbose=True,
                depth_tool=False):
    w = sim.make_world(task, seed)
    agent = agent_factory(w)
    os.makedirs(out_dir, exist_ok=True)
    log = open(os.path.join(out_dir, "log.jsonl"), "w", encoding="utf-8")

    def save(images, turn):
        for name, img in images.items():
            img.save(os.path.join(out_dir, f"turn{turn:03d}_{name}.png"))

    images, vis = render.render_all(w)
    save(images, 0)
    task_text = prompt.task_message(sim.TASKS[task]["instruction"], max_turns)
    agent.start(task_text, images)
    log.write(json.dumps({"turn": 0, "task_text": task_text, "visible_px": vis,
                          "truth": _truth(w)}) + "\n")

    t_start = time.time()
    end_reason, declared_done, done_summary = "turn_budget", False, None
    stats = {"warnings": 0, "no_tool_turns": 0, "close_attempts": 0, "empty_closes": 0,
             "hires_requests": 0, "depth_requests": 0, "cost_usd": 0.0, "tokens": {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0}}
    turn = 0
    for turn in range(1, max_turns + 1):
        if time.time() - t_start > max_minutes * 60:
            end_reason = "time_budget"
            turn -= 1
            break
        try:
            action, info = agent.act()
        except Exception as e:                       # API error etc.: log and stop
            log.write(json.dumps({"turn": turn, "error": repr(e)}) + "\n")
            end_reason = f"error: {type(e).__name__}"
            break
        if info.get("usage"):
            for k, v in info["usage"].items():
                stats["tokens"][k] += v
            stats["cost_usd"] += info.get("cost_usd") or 0.0

        rec = {"turn": turn, "model": info,
               "action": None if action is None else {"name": action.name, "args": action.args}}
        warnings, is_error = [], False

        if info.get("refusal"):
            end_reason = "refusal"
            log.write(json.dumps(rec) + "\n")
            break
        if action is None:
            stats["no_tool_turns"] += 1
            text, images = "No tool was called. Continue the task by calling exactly one tool.", {}
        elif action.name == "done":
            declared_done, done_summary, end_reason = True, action.args.get("summary"), "model_declared_done"
            rec["truth"] = _truth(w)
            log.write(json.dumps(rec) + "\n")
            if verbose:
                print(f"turn {turn:2d}  done: {done_summary}")
            break
        elif action.name == "get_head_image_hires":
            stats["hires_requests"] += 1
            hi, _ = render.render_all(w, hires=True)
            images = {"head_left_hires": hi["head_left"]}
            save(images, turn)
            text = "OK: high-resolution head_left image attached."
        elif action.name == "measure_point":
            stats["depth_requests"] += 1
            text, is_error, rec["point"] = measure_point(w, action.args)
            images = {}                               # nothing moved: no new images
        elif action.name in TOOL_FUNCS:
            held_before = w.held
            try:
                text, warnings = TOOL_FUNCS[action.name](w, action.args)
            except (KeyError, ValueError, TypeError) as e:
                text, is_error = f"Error: bad arguments for {action.name}: {e}", True
            if action.name == "set_gripper" and action.args.get("state") == "closed":
                stats["close_attempts"] += 1
                if held_before is None and w.held is None:
                    stats["empty_closes"] += 1        # closed on nothing (ground truth)
            images, vis = render.render_all(w)
            save(images, turn)
            rec["visible_px"] = vis
        else:
            text, is_error, images = f"Error: unknown tool {action.name}.", True, {}

        stats["warnings"] += len(warnings)
        text = " ".join([text] + warnings) + f" (Turn {turn} of {max_turns} used.)"
        agent.observe(action, text, images, is_error=is_error)
        rec.update({"result_text": text, "warnings": warnings, "truth": _truth(w)})
        log.write(json.dumps(rec) + "\n")
        log.flush()
        if verbose:
            a = "(no tool)" if action is None else f"{action.name} {action.args}"
            c = f"  ${stats['cost_usd']:.3f}" if info.get("usage") else ""
            print(f"turn {turn:2d}  {a}{'  ' + ' | '.join(warnings) if warnings else ''}{c}")

    outcome = sim.score(w)
    result = {
        "task": task, "seed": seed, "sim_version": sim.SIM_VERSION, "feedback_version": sim.FEEDBACK_VERSION,
        "depth_tool": depth_tool,
        "decision_maker": agent.kind,
        "model": getattr(agent, "model", None), "effort": getattr(agent, "effort", None),
        "turns_used": turn, "max_turns": max_turns, "end_reason": end_reason,
        "declared_done": declared_done, "done_summary": done_summary,
        "success": outcome["success"],
        "false_completion": declared_done and not outcome["success"],
        "outcome": outcome, "stats": stats,
        "wall_clock_s": round(time.time() - t_start, 1),
        "note": "success is scored from simulator ground truth after the episode; "
                "the model never received a success signal.",
    }
    stats["cost_usd"] = round(stats["cost_usd"], 4)
    with open(os.path.join(out_dir, "result.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    log.close()
    return result
