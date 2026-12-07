"""Entry point.

  uv run python run.py --agent oracle --task ball_into_bowl --seeds 0        # free harness test
  uv run python run.py --agent claude --task ball_into_bowl --seeds 0        # real model, costs money
  uv run python run.py --agent claude --model claude-opus-5-5 claude-haiku-5-5 \
         --task ball_into_bowl block_into_box --seeds 5 6 7 8 9 \
         --depth-tool both --max-cost 5                                      # several models, with and without the tool

The API key comes from the user environment variable VLM_HARNESS_API_KEY (see
agents.api_key), or else from the SDK's usual places such as ANTHROPIC_API_KEY.
It is never written to code, logs or results.
"""
import argparse
import datetime
import json
import os
import sys

import agents
import harness
import sim

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # Windows console
    p = argparse.ArgumentParser()
    p.add_argument("--agent", choices=["claude", "oracle"], required=True)
    p.add_argument("--task", choices=list(sim.TASKS), nargs="+", required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--model", nargs="+", default=["claude-opus-5-5"])
    p.add_argument("--effort", default="low", choices=["low", "medium", "high", "xhigh", "max"])
    p.add_argument("--max-turns", type=int, default=40)
    p.add_argument("--max-minutes", type=float, default=20)
    p.add_argument("--depth-tool", choices=["off", "on", "both"], default="off",
                   help="give the model the measure_point (pixel-to-3D) tool, our experiment; "
                        "'both' runs every episode twice, without and with it")
    p.add_argument("--max-cost", type=float, default=None,
                   help="stop starting new episodes once the estimated cost of this "
                        "command reaches this many dollars")
    p.add_argument("--keep-going", action="store_true",
                   help="carry on after an episode that ended in an API error "
                        "(by default the whole command stops, so a bad request costs one call)")
    a = p.parse_args()

    if a.agent == "claude" and not (agents.api_key() or os.environ.get("ANTHROPIC_API_KEY")):
        print(f"Note: neither {agents.KEY_VAR} nor ANTHROPIC_API_KEY is set; the SDK will try other credentials.")

    conditions = {"off": [False], "on": [True], "both": [False, True]}[a.depth_tool]
    models = a.model
    if a.agent == "oracle":
        conditions, models = [False], [None]   # the oracle reads ground truth; no model, no tool
    spent = 0.0
    # Seed is the outer loop, so a stop part-way (cost cap, error) still leaves every
    # model and condition with the same seeds.
    for seed in a.seeds:
        for task in a.task:
            for model in models:
                for depth in conditions:
                    if a.max_cost is not None and spent >= a.max_cost:
                        print(f"Stopping: estimated cost ${spent:.2f} reached --max-cost {a.max_cost}.")
                        return
                    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
                    who = (model + ("+depth" if depth else "")) if a.agent == "claude" else "oracle"
                    out = os.path.join(HERE, "runs", f"{task}__{who}__seed{seed}__{stamp}")
                    if a.agent == "claude":
                        factory = lambda w, m=model, d=depth: agents.ClaudeAgent(m, a.effort, depth_tool=d)
                    else:
                        factory = lambda w: agents.ScriptedOracle(w)
                    print(f"=== {task} | {who} | seed {seed} -> runs/{os.path.basename(out)}")
                    r = harness.run_episode(task, seed, factory, out, a.max_turns, a.max_minutes,
                                            depth_tool=depth)
                    spent += r["stats"]["cost_usd"]
                    print(json.dumps({k: r[k] for k in ("turns_used", "end_reason", "declared_done",
                                                        "success", "false_completion")}))
                    print(f"cost estimate: ${r['stats']['cost_usd']}  tokens: {r['stats']['tokens']}"
                          f"  (this command so far: ${spent:.2f})")
                    if r["end_reason"].startswith("error") and not a.keep_going:
                        print("Stopping: the episode ended in an API error; the error is in "
                              f"runs/{os.path.basename(out)}/log.jsonl. Use --keep-going to ignore errors.")
                        return


if __name__ == "__main__":
    main()
