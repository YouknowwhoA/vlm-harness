"""Results table and failure evidence, built only from what is on disk in runs/.

  uv run python summarize.py                    # table -> stdout and RESULTS.md
  uv run python summarize.py --trace <run_dir>  # turn-by-turn trace of one run

Failure categories are the four that Pantograph's article lists:
  1. false completion claim   the model called done but ground truth says not done
  2. depth misjudgment        the gripper closed on nothing (empty_closes), or the
                              object was released in the wrong place. "Depth" here
                              means distance from the camera along its viewing
                              direction, which for the head cameras is mostly the
                              robot's forward axis, not height.
  3. lost after occlusion     the target was hidden from both head cameras by the
                              robot's own arm and was never picked up afterwards
  4. impossible pose          the model commanded something the robot cannot do
                              (WARNINGs: out of reach, into the table, over a limit)

The script only collects EVIDENCE for each category and SUGGESTS one with a fixed
rule (see suggest()). The final category is a human judgment made by looking at the
images and the thinking summaries; it lives in attribution.json and the table shows
"(?)" until "confirmed" is set to true there.

Scripted-oracle runs are a harness self-test. They are listed separately and never
mixed into the model table.
"""
import argparse
import glob
import json
import math
import os
import re

import sim

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "runs")


def load_run(run_dir):
    """-> (result dict, list of per-turn log records) or None if the run is incomplete."""
    rp, lp = os.path.join(run_dir, "result.json"), os.path.join(run_dir, "log.jsonl")
    if not (os.path.exists(rp) and os.path.exists(lp)):
        return None
    with open(rp, encoding="utf-8") as f:
        result = json.load(f)
    with open(lp, encoding="utf-8") as f:
        log = [json.loads(line) for line in f if line.strip()]
    return result, log


# The final comparison uses runs from the second batch on (first run of it: 2026-12-05
# 23:27:46). From there every model and condition was run once per task and seed, side by
# side. The six first-batch runs (seeds 0-2, baseline only) stay in the full table above
# it but are left out here, so no seed counts twice for one condition.
FINAL_FROM = "20261205-232700"


def in_final_set(run_name, result):
    stamp = run_name.rsplit("__", 1)[-1]       # folder names end in __YYYYMMDD-HHMMSS
    return sim_version(result) == sim.SIM_VERSION and stamp >= FINAL_FROM


# Calling done is not the same as claiming success. Haiku often called done with "I did
# not complete the task ...", an honest report of failure. result.json's false_completion
# field counts every done on a failed task; the table below uses done_claim() instead.
# The patterns were written by reading every done summary of a failed run (2026-12-06).
_SAID_FAILED = re.compile(
    r"did not (complete|finish)|not completed|is not in the|rather than|just outside|"
    r"landed beside|^attempted|never (placed|put|held)|outside the|in front of the", re.I)
_UNSURE = re.compile(r"not fully|not certain|unsure|unclear|may still be|may not be", re.I)


def done_claim(result):
    """What the model said when it called done: 'claimed success', 'said it failed',
    'unsure', or None if it never called done."""
    if not result["declared_done"]:
        return None
    text = result.get("done_summary") or ""
    if _SAID_FAILED.search(text):           # checked first: "rather than inside ... not fully complete"
        return "said it failed"
    if _UNSURE.search(text):
        return "unsure"
    return "claimed success"


def feedback_version(result):
    """Version of the move tools' result text (runs from before the field existed are 1)."""
    return result.get("feedback_version", 1)


def obs_label(result):
    """Which observation condition the run used (runs from before the field existed are rgb)."""
    return "rgb + pixel-to-3D tool" if result.get("depth_tool") else "rgb"


def sim_version(result):
    """Physics version the run was made with (runs from before the field existed are v1)."""
    return result.get("sim_version", 1)


def _warning_kind(text):
    if "outside the arm's reach" in text:
        return "reach"
    if "driving the hand into" in text:
        return "into_surface"
    return "limit"          # per-call step limit, rotation limit, maximum height


def evidence(result, log):
    """Walk the log once and collect the facts each failure category is judged on.
    Everything here comes from ground truth in the log; the model never saw it."""
    task = sim.TASKS[result["task"]]
    tgt, cont = task["target"], task["container"]
    ev = {"empty_closes": [], "releases": [], "head_hidden_turns": [],
          "all_hidden_turns": [], "warnings": {}, "ever_held": False,
          "last_held_turn": None, "point_hits": []}
    held_before = None
    for rec in log:
        turn, truth, act = rec["turn"], rec.get("truth"), rec.get("action")
        if truth is None:                       # an errored turn has no state
            continue
        if rec.get("point"):                    # pixel-to-3D tool: what the chosen pixel was really on
            ev["point_hits"].append(rec["point"]["hit"] or "nothing")
        hand, obj, c = truth["hand"], truth["objects"][tgt], truth["objects"][cont]
        held = truth["held"]
        if held == tgt:
            ev["ever_held"], ev["last_held_turn"] = True, turn

        # depth: the gripper closed and nothing was in it
        if act and act["name"] == "set_gripper" and act["args"].get("state") == "closed" \
                and held_before is None and held is None:
            dxy = math.hypot(hand[0] - obj[0], hand[1] - obj[1])
            dz = hand[2] - obj[2]               # + means fingertips above the object's centre
            ev["empty_closes"].append({"turn": turn, "xy_off_cm": round(dxy, 1),
                                       "z_off_cm": round(dz, 1)})
        # placement: where the object ended up when the gripper let go of it
        if act and act["name"] == "set_gripper" and act["args"].get("state") == "open" \
                and held_before == tgt:
            # Measured at the hand, i.e. where it was let go. (The object's own final
            # position is no use here: one that falls in slides to fit inside.)
            d = math.hypot(hand[0] - c[0], hand[1] - c[1])
            ev["releases"].append({"turn": turn, "dist_to_container_cm": round(d, 1),
                                   "off_table": "LOST" in obj})

        # occlusion: pixels of the target visible in each camera (ID buffer)
        vis = rec.get("visible_px")
        if vis and held != tgt and "LOST" not in obj:
            head = vis["head_left"].get(tgt, 0) + vis["head_right"].get(tgt, 0)
            if head == 0:
                ev["head_hidden_turns"].append(turn)
                if vis.get("wrist", {}).get(tgt, 0) == 0:
                    ev["all_hidden_turns"].append(turn)

        for wtext in rec.get("warnings", []):
            k = _warning_kind(wtext)
            ev["warnings"][k] = ev["warnings"].get(k, 0) + 1
        held_before = held

    # "lost after occlusion" candidate: hidden from both head cameras at some point
    # and never in the gripper after the first time that happened.
    first_hidden = ev["head_hidden_turns"][0] if ev["head_hidden_turns"] else None
    ev["lost_candidate"] = (first_hidden is not None
                            and (ev["last_held_turn"] is None or ev["last_held_turn"] < first_hidden))
    return ev


def suggest(result, ev):
    """A fixed, deliberately simple rule. It is a starting point for a human, not a verdict.

    Root cause first: what stopped the object from getting into the container?
    A false completion claim is reported as the category only when nothing else explains
    the failure, because the 'declared done' and 'success' columns already show it.
    """
    if result["success"]:
        return "-"
    if result["end_reason"].startswith("error") or result["end_reason"] == "refusal":
        return "not a task failure (" + result["end_reason"] + ")"
    if not ev["ever_held"]:
        if ev["empty_closes"]:
            return "depth misjudgment"
        if ev["lost_candidate"]:
            return "lost after occlusion"
        if ev["warnings"]:
            return "impossible pose"
    elif ev["releases"]:
        return "depth misjudgment"            # had it, let go in the wrong place
    if result["false_completion"]:
        return "false completion claim"
    return "none of the four fits"


def evidence_text(result, ev):
    parts = []
    if result["false_completion"]:
        parts.append("false claim")
    if ev["empty_closes"]:
        e = ev["empty_closes"]
        parts.append(f"{len(e)} empty close(s): " + ", ".join(
            f"t{x['turn']} xy {x['xy_off_cm']} z {x['z_off_cm']:+}" for x in e))
    for r in ev["releases"]:
        where = "off the table" if r["off_table"] else f"{r['dist_to_container_cm']} cm from container centre"
        parts.append(f"released t{r['turn']} {where}")
    if result["outcome"]["target_held_at_end"]:
        parts.append("still in the gripper at the end")
    if ev["point_hits"]:
        parts.append(f"3D tool x{len(ev['point_hits'])} (pixel was on: " + ", ".join(ev["point_hits"]) + ")")
    if ev["head_hidden_turns"]:
        parts.append(f"target hidden from both head cams on {len(ev['head_hidden_turns'])} turn(s)"
                     + (f", from all 3 on {len(ev['all_hidden_turns'])}" if ev["all_hidden_turns"] else ""))
    if ev["warnings"]:
        parts.append("warnings: " + ", ".join(f"{k} x{v}" for k, v in sorted(ev["warnings"].items())))
    return "; ".join(parts) or "-"


def load_attribution():
    """Human-reviewed categories: {run_dir_name: {"category", "confirmed", "reason"}}."""
    p = os.path.join(HERE, "attribution.json")
    if not os.path.exists(p):
        return {}
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def build_table():
    attribution = load_attribution()
    model_rows, oracle_rows = [], []
    for d in sorted(glob.glob(os.path.join(RUNS, "*"))):
        loaded = load_run(d)
        if loaded is None:
            continue
        result, log = loaded
        name = os.path.basename(d)
        if result["model"] is None:             # scripted oracle: keep apart
            oracle_rows.append((name, result))
            continue
        ev = evidence(result, log)
        a = attribution.get(name)
        if result["success"]:
            category = "-"
        elif a:
            category = a["category"] + ("" if a.get("confirmed") else " (?)")
        else:
            category = suggest(result, ev) + " (auto, ?)"
        model_rows.append((name, result, ev, category))

    out = ["# Results", "",
           "Generated by `summarize.py` from `runs/*/result.json` and `log.jsonl`. "
           "Success is simulator ground truth, scored after the episode. "
           "`(?)` = failure category not yet confirmed by a human; "
           "`(auto, ?)` = only the script's rule, nobody has looked at the run.", ""]

    out += ["## Model rollouts", ""]
    if not model_rows:
        out += ["No model rollouts on disk yet.", ""]
    else:
        out += ["| model | effort | observation | sim | task | seed | turns | ended by | declared done | success | failure category | evidence (ground truth) | est. cost |",
                "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for name, r, ev, category in model_rows:
            out.append(f"| {r['model']} | {r['effort']} | {obs_label(r)} | v{sim_version(r)} | {r['task']} | {r['seed']} | "
                       f"{r['turns_used']}/{r['max_turns']} | {r['end_reason']} | "
                       f"{'yes' if r['declared_done'] else 'no'} | {'yes' if r['success'] else 'no'} | "
                       f"{category} | {evidence_text(r, ev)} | ${r['stats']['cost_usd']:.2f} |")
        out.append("")
        # Totals per model, observation condition and task, over the final comparison set.
        # Aborted runs (API error, refusal) are not attempts and are counted separately.
        groups, aborted, seen, duplicates = {}, 0, set(), []
        for name, r, ev, category in model_rows:          # sorted by name: earliest run first
            if not in_final_set(name, r):
                continue
            # One run per model, setting, task and seed. If a seed was run twice (a process
            # was stopped and restarted), keep the earlier run, whatever its outcome.
            ident = (r["model"], r["effort"], feedback_version(r), obs_label(r), r["task"], r["seed"])
            if ident in seen:
                duplicates.append(name)
                continue
            seen.add(ident)
            if r["end_reason"].startswith("error") or r["end_reason"] == "refusal":
                aborted += 1
                continue
            cond = (r["model"], r["effort"], f"v{feedback_version(r)}", obs_label(r))
            for key in (cond + (r["task"],), cond + ("all tasks",)):
                g = groups.setdefault(key, {"n": 0, "ok": 0, "false": 0, "gaveup": 0, "unsure": 0, "budget": 0, "turns": 0, "empty": 0,
                                            "warn": 0, "depth": 0, "rel": 0.0, "rel_n": 0, "cost": 0.0})
                g["n"] += 1
                g["ok"] += r["success"]
                claim = done_claim(r)
                g["false"] += (not r["success"]) and claim == "claimed success"
                g["gaveup"] += (not r["success"]) and claim == "said it failed"
                g["unsure"] += (not r["success"]) and claim == "unsure"
                g["budget"] += r["end_reason"] in ("turn_budget", "time_budget")
                g["turns"] += r["turns_used"]
                g["empty"] += r["stats"]["empty_closes"]
                g["warn"] += r["stats"]["warnings"]
                g["depth"] += r["stats"].get("depth_requests", 0)
                if ev["releases"]:
                    g["rel"] += ev["releases"][-1]["dist_to_container_cm"]
                    g["rel_n"] += 1
                g["cost"] += r["stats"]["cost_usd"]
        out += ["### Final comparison", "",
                f"Sim v{sim.SIM_VERSION}, runs from the second batch on: one run per model, condition, "
                "task and seed. The six first-batch runs are in the table above but not here. "
                "Feedback v1: move results repeated the command even when the hand was stopped early; "
                "v2: they give the distance actually moved."
                + (f" {aborted} run(s) that ended in an API error or refusal are left out." if aborted else "")
                + (" Left out as a repeat of an earlier run of the same seed: "
                   + ", ".join(f"`{d}`" for d in duplicates) + "." if duplicates else ""), "",
                "| model | effort | feedback | observation | task | runs | success | failed: claimed success (false claim) | failed: said it failed | failed: unsure | failed: ran out of turns | mean turns | empty grasps | warnings | 3D tool calls | mean distance from container centre at release (cm) | mean est. cost |",
                "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for (model, effort, fb, obs, task), g in sorted(groups.items()):
            n = g["n"]
            out.append(f"| {model} | {effort} | {fb} | {obs} | {task} | {n} | {g['ok']}/{n} | {g['false']}/{n} | {g['gaveup']}/{n} | {g['unsure']}/{n} | {g['budget']}/{n} | "
                       f"{g['turns'] / n:.1f} | {g['empty']} | {g['warn']} | {g['depth']} | "
                       f"{g['rel'] / max(g['rel_n'], 1):.1f} | ${g['cost'] / n:.2f} |")
        out.append("")
        total = sum(r["stats"]["cost_usd"] for _, r, _, _ in model_rows)
        out += [f"Estimated API cost of all model rollouts listed: ${total:.2f} "
                "(from token counts x list prices; the bill is the source of truth).", "",
                "These are small samples: observations, not success rates.", ""]

        reviewed = [(n, attribution[n]) for n, r, _, _ in model_rows if n in attribution and not r["success"]]
        if reviewed:
            out += ["### Why each failure got its category", ""]
            for n, a in reviewed:
                status = "confirmed" if a.get("confirmed") else "PROPOSED, not yet reviewed"
                out.append(f"- `{n}`: **{a['category']}** ({status}). {a.get('reason', '')}")
            out.append("")

    out += ["## Harness self-test (scripted oracle)", "",
            "The oracle reads the simulator's ground truth. It only shows that the loop, "
            "physics and logging work. It is not a model and must not be compared with one.", ""]
    counts = {}
    for name, r in oracle_rows:
        c = counts.setdefault((sim_version(r), r["task"]), [0, 0])
        c[0] += 1
        c[1] += r["success"]
    if counts:
        out += ["| sim | task | oracle runs on disk | success |", "|---|---|---|---|"]
        for (ver, task), (n, ok) in sorted(counts.items()):
            out.append(f"| v{ver} | {task} | {n} | {ok}/{n} |")
    return "\n".join(out) + "\n"


def trace(run_dir):
    """One line per turn: what the model did next to what was really true."""
    result, log = load_run(run_dir)
    task = sim.TASKS[result["task"]]
    tgt = task["target"]
    print(f"{os.path.basename(run_dir)}  success={result['success']}  end={result['end_reason']}")
    for rec in log:
        truth, act, m = rec.get("truth"), rec.get("action"), rec.get("model", {})
        if rec.get("error"):
            print(f"t{rec['turn']:02d} ERROR {rec['error']}")
            continue
        a = "-" if not act else f"{act['name']} {json.dumps(act['args'])}"
        line = f"t{rec['turn']:02d} {a}"
        if truth:
            hand, obj = truth["hand"], truth["objects"][tgt]
            dxy = math.hypot(hand[0] - obj[0], hand[1] - obj[1])
            line += f" | hand->{tgt} xy {dxy:.1f} z {hand[2] - obj[2]:+.1f} held={truth['held']}"
        vis = rec.get("visible_px")
        if vis:
            line += " | px " + "/".join(str(vis[c].get(tgt, 0)) for c in ("head_left", "head_right", "wrist") if c in vis)
        for wtext in rec.get("warnings", []):
            line += f" | {_warning_kind(wtext).upper()}"
        if rec.get("point"):
            line += f" | pixel was on: {rec['point']['hit']} -> {rec.get('result_text', '')[:140]}"
        print(line)
        for s in (m.get("thinking_summary") or []) + (m.get("text") or []):
            print("      > " + " ".join(s.split())[:400])
    if result.get("done_summary"):
        print("done summary:", result["done_summary"])
    print("outcome:", json.dumps(result["outcome"]))


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # Windows console
    p = argparse.ArgumentParser()
    p.add_argument("--trace", help="run directory (or its name under runs/) to print turn by turn")
    a = p.parse_args()
    if a.trace:
        trace(a.trace if os.path.isdir(a.trace) else os.path.join(RUNS, a.trace))
    else:
        table = build_table()
        with open(os.path.join(HERE, "RESULTS.md"), "w", encoding="utf-8") as f:
            f.write(table)
        print(table)
