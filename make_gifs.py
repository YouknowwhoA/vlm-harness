"""Comparison GIFs from the camera frames saved during rollouts. No API calls.

  uv run python make_gifs.py          # writes docs/*.gif

Each panel shows one rollout: head_left camera on top, wrist camera below, and a caption
with the turn and the action the model chose. Rollouts are picked by model, settings,
task and seed (the earliest run of that combination). The last frame of each panel adds
what the model said when it called done and what the ground truth was.
"""
import glob
import json
import os

from PIL import Image, ImageDraw, ImageFont

import sim
import summarize

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "docs")
CAM_W, CAM_H = 320, 240        # each camera image is shown at half size
BAR = 46                       # caption height per panel
FRAME_MS, HOLD_MS = 700, 3500  # per turn, and how long the final frame stays


def font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:              # older Pillow without sizes
        return ImageFont.load_default()


TITLE, SMALL = font(15), font(12)


def find_run(model, task, seed, depth=False, feedback=1):
    """Earliest sim-v2 run directory with these settings."""
    for d in sorted(glob.glob(os.path.join(summarize.RUNS, "*"))):
        loaded = summarize.load_run(d)
        if loaded is None:
            continue
        r, _ = loaded
        if (r["model"], r["task"], r["seed"], bool(r.get("depth_tool")),
                summarize.feedback_version(r), summarize.sim_version(r)) == \
                (model, task, seed, depth, feedback, sim.SIM_VERSION):
            return d
    raise LookupError(f"no run for {model} {task} seed {seed} depth={depth} feedback={feedback}")


def short_action(a):
    if a is None:
        return "(no tool call)"
    args = a["args"]
    if a["name"] == "move_hand":
        return f"move_hand fwd {args['forward_cm']:+g} left {args['left_cm']:+g}"
    if a["name"] == "move_z":
        return f"move_z {args['up_cm']:+g}"
    if a["name"] == "set_gripper":
        return f"gripper {args['state']}"
    if a["name"] == "measure_point":
        return f"measure_point {args['camera']} ({args['x']},{args['y']})"
    return a["name"]


def panel_frames(run_dir):
    """-> list of (head_left image, wrist image, caption) per turn, plus the final summary.
    Turns that produce no new images (measure_point, done) reuse the previous ones."""
    result, log = summarize.load_run(run_dir)
    frames, last = [], None
    for rec in log:
        t = rec["turn"]
        paths = [os.path.join(run_dir, f"turn{t:03d}_{c}.png") for c in ("head_left", "wrist")]
        if all(os.path.exists(p) for p in paths):
            last = [Image.open(p).convert("RGB").resize((CAM_W, CAM_H)) for p in paths]
        warn = "  WARNING" if rec.get("warnings") else ""
        caption = "start" if t == 0 else f"turn {t}: {short_action(rec.get('action'))}{warn}"
        frames.append((last[0], last[1], caption))
    claim = summarize.done_claim(result) or result["end_reason"]
    truth = "SUCCESS" if result["success"] else "FAILED"
    final = f"model said: {claim}  |  ground truth: {truth}"
    return frames, final, result


def draw_panel(head, wrist, title, caption, final=None):
    img = Image.new("RGB", (CAM_W, CAM_H * 2 + BAR + 24), (25, 25, 30))
    d = ImageDraw.Draw(img)
    d.text((8, 4), title, fill=(255, 255, 255), font=TITLE)
    img.paste(head, (0, 24))
    img.paste(wrist, (0, 24 + CAM_H))
    y = 24 + CAM_H * 2 + 4
    d.text((8, y), caption, fill=(220, 220, 220), font=SMALL)
    if final:
        ok = "SUCCESS" in final
        d.text((8, y + 20), final, fill=(120, 230, 120) if ok else (255, 110, 110), font=SMALL)
    return img


def compare(runs, titles, path):
    """Side-by-side GIF. The shorter rollout holds its last frame until the longer ends."""
    data = [panel_frames(r) for r in runs]
    n = max(len(f) for f, _, _ in data)
    gif = []
    for i in range(n):
        panels = []
        for (frames, final, _), title in zip(data, titles):
            head, wrist, cap = frames[min(i, len(frames) - 1)]
            done = i >= len(frames) - 1
            panels.append(draw_panel(head, wrist, title, cap, final if done else None))
        row = Image.new("RGB", (sum(p.width for p in panels) + 8 * (len(panels) - 1), panels[0].height), (60, 60, 66))
        x = 0
        for p in panels:
            row.paste(p, (x, 0))
            x += p.width + 8
        gif.append(row)
    durations = [FRAME_MS] * (len(gif) - 1) + [HOLD_MS]
    gif[0].save(path, save_all=True, append_images=gif[1:], duration=durations, loop=0, optimize=True)
    print(f"wrote {os.path.relpath(path, HERE)}: {len(gif)} frames, {os.path.getsize(path) // 1024} KB")


def main():
    os.makedirs(OUT, exist_ok=True)
    # 1. Same layout, two models. Haiku finishes sooner, but leaves the block on the rim
    #    and reports it as inside; Opus takes longer and gets it in.
    compare([find_run("claude-opus-5-5", "block_into_box", 9),
             find_run("claude-haiku-5-5", "block_into_box", 9, feedback=2)],
            ["Opus 5.5 (RGB only)", "Haiku 5.5 (RGB only)"],
            os.path.join(OUT, "opus_vs_haiku_block_seed9.gif"))
    # 2. Same model and layout, without and with the pixel-to-3D tool.
    compare([find_run("claude-opus-5-5", "ball_into_bowl", 4),
             find_run("claude-opus-5-5", "ball_into_bowl", 4, depth=True)],
            ["Opus 5.5, RGB only", "Opus 5.5, RGB + pixel-to-3D tool"],
            os.path.join(OUT, "rgb_vs_3d_tool_ball_seed4.gif"))
    # 3. One rollout: Haiku lowers the block onto the rim, gets "driving the hand into an
    #    object below it", reads it as the box floor, lets go and reports success.
    compare([find_run("claude-haiku-5-5", "block_into_box", 0, depth=True)],
            ["Haiku 5.5, rim read as box floor"],
            os.path.join(OUT, "haiku_rim_false_claim.gif"))


if __name__ == "__main__":
    main()
