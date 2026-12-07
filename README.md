# vlm-harness

A small, hand-written agent harness that lets a vision-language model drive a simulated
tabletop robot through tool calls. I built it to understand how a harness like the one in
Pantograph's article ["Benchmarking Frontier LLMs on Robots"](https://pantograph.com/journal/vlm-harness)
(2026-09-17) works, by writing every part myself.

**What this is not.** It is not a reproduction of Pantograph's benchmark. Their robot,
prompt text, tool list and code are not public. Everything here is my own implementation
of the *ideas* the article describes, on a toy simulator. Their numbers (GPT-6 Astra 36%,
Claude Fable 5.1 15%, human teleop 100%) come from a real robot and are not comparable
with anything in this repo.

## What it looks like

Same layout (`block_into_box`, seed 9), two models, RGB only. Haiku finishes sooner, leaves
the block on the box's near rim and reports it as inside; Opus takes longer and gets it in.

![Opus vs Haiku](docs/opus_vs_haiku_block_seed9.gif)

Same model and layout (`ball_into_bowl`, seed 4), without and with the pixel-to-3D tool:
27 turns against 12.

![RGB vs 3D tool](docs/rgb_vs_3d_tool_ball_seed4.gif)

Haiku lowers the block onto the rim, gets "driving the hand into an object below it", reads
it as the floor of the box, lets go and reports success
([docs/haiku_rim_false_claim.gif](docs/haiku_rim_false_claim.gif)).

Each panel: head_left camera on top, wrist camera below, the model's action underneath, and
on the last frame what the model said against the ground truth. Made from the saved frames
by `make_gifs.py`, no API calls.

## Run it

```
uv sync
uv run python run.py --agent oracle --task ball_into_bowl --seeds 0     # free harness self-test
uv run python run.py --agent claude --task ball_into_bowl --seeds 0     # real model, costs money
uv run python run.py --agent claude --model claude-opus-5-5 claude-haiku-5-5 --task ball_into_bowl block_into_box --seeds 5 6 7 8 9 --depth-tool both --max-cost 5   # models x with/without the pixel-to-3D tool
uv run python summarize.py                                              # results table -> RESULTS.md
uv run python summarize.py --trace <run folder name>                    # one run, turn by turn
uv run python make_gifs.py                                              # docs/*.gif from saved frames
```

`runs/` in this repository has every rollout's `result.json` and `log.jsonl`. The per-turn
camera PNGs (74 MB) are not committed; a new run writes them next to its log.

The API key is read from a user environment variable, `VLM_HARNESS_API_KEY`, set once by
hand (see `agents.api_key`). It has its own name so that Claude Code, which reads
`ANTHROPIC_API_KEY`, never picks it up. It is never in code, logs or results.

| file | what it holds |
|---|---|
| `sim.py` | the world: table, objects, hand, physics of each tool, ground-truth scoring |
| `render.py` | the three camera images (Pillow), plus a per-object visible-pixel count for the log |
| `prompt.py` | the one system prompt and the tool schemas |
| `agents.py` | `ClaudeAgent` (Messages API) and `ScriptedOracle` (harness test, not a model) |
| `harness.py` | the loop, budgets, warnings, logging |
| `run.py` | command line entry point |
| `summarize.py` | results table and failure evidence from `runs/` |
| `make_gifs.py` | comparison GIFs from the saved camera frames |
| `attribution.json` | reviewed failure labels for individual runs |

## The six parts of the harness

For each part: what the article says, then what this repo does. "Ours" marks a choice I
made because the article does not say, or because I chose differently.

### 1. Observation — what the model sees

*Article:* each turn the model gets 3 camera images (480p) and its own history of actions
and results. No coordinates, no depth.

*Here:* `render.py` draws three 640x480 images after every action; `agents.image_blocks`
puts a text label (`head_left:` ...) before each one. The history is the Messages API
`messages` list, which only ever grows (`ClaudeAgent.messages`). Tool results are short
text such as `OK: moved the hand +10.0 cm forward`; they repeat the command, not the
resulting position.

- Ours: the camera layout (a head stereo pair behind and above the arm, plus a wrist
  camera). The article says three cameras but not where they are.
- Ours: a `get_head_image_hires` tool that returns a 1280x960 head image for one turn.
- Ours: the simulator itself. Flat-shaded shapes are far easier to see than a real scene.

### 2. Tools — what the model can do

*Article:* parameterised mid-level primitives (move the hand along an axis, rotate the
base, raise the lift). One general prompt for every task.

*Here:* `prompt.py` defines six tools: `move_hand(forward_cm, left_cm)`, `move_z(up_cm)`,
`rotate_base(degrees)`, `set_gripper(state)`, `get_head_image_hires()`, `done(summary)`.
There is one system prompt for both tasks; the task sentence appears only in the first
user message (`prompt.task_message`).

- Ours: the exact tool names, parameters and the prompt wording.
- Ours: `strict: true` on every tool, so arguments always match the schema.
- Ours, off by default: `measure_point(camera, x, y)`, a pixel-to-3D tool, switched on
  with `--depth-tool on`. The model names a pixel in one of the images and gets back where
  that surface is relative to the fingertips, in the same forward / left / up centimetres
  the move tools take. It costs a turn and returns no new images. The reply does not say
  what object the pixel is on (the log does, for analysis), and the point is on the
  visible surface, not the object's centre. The article's setup gives the model no depth
  at all, so this is a separate condition, reported separately.

  It does much more than a depth camera. A depth camera gives one number per pixel: how
  far the surface is from the camera, measured along the camera's own z axis (its viewing
  direction, not the table's up direction). This tool also does the geometry a robot
  stack would do next: turn pixel + depth into a 3D point with the camera's parameters,
  move it into the robot's frame, and subtract the fingertip position. So it tests "give
  the model a ready-made position", not "give the model depth". The tool description the
  model sees still opens with "Depth camera reading"; I left that text unchanged so all
  runs with the tool saw the same words. The values are exact; a real sensor is noisy.

### 3. Action execution — turning a tool call into motion

*Article:* does not describe the executor. On their robot this is real control code.

*Here:* `harness.TOOL_FUNCS` maps a tool name to a function in `sim.py`. Each function
moves the hand as far as is physically possible and returns `(result text, warnings)`.
A grasp only succeeds if the fingertips are within 3 cm horizontally and inside a narrow
height band around the object (`GRASP_XY`, `GRASP_Z_BELOW`, `GRASP_Z_ABOVE`), so a depth
error produces an empty grasp instead of a lucky one.

- Ours: `set_gripper` returns `OK: gripper closed.` whether or not it caught anything.
  The model has to check the images, like a gripper with no force feedback.
- Ours: all of the physics, including the 30 cm / 90 degree per-call limits.
- Ours: `SIM_VERSION`. In v1 an object released over a container's wall stayed balanced
  on the rim. The first real rollout dropped the ball 5.1 cm off the bowl's centre and
  was scored a failure for it, which a real ball would not have been. In v2 an object
  released with its centre over the opening falls in. Two more fixes went into v2 after
  a full read-through, before any further model run: a held object no longer triggers a
  false "driving into the table" warning after a low grasp, and a push can no longer
  move an object through a container wall. Every `result.json` records the version, and
  `summarize.py` never adds up runs from different versions. v2 is frozen.

Known simplifications I am leaving alone (the point is the harness, not the physics):

- An open gripper passes through objects; only a closed, empty gripper pushes them.
- An object released over a container wall with its centre outside the opening stays
  on the rim instead of falling off. It is scored as a failure either way.
- The hand is not blocked sideways by a container; it is lifted over the rim with a warning.
- For a given seed both tasks use the same layout (same positions, different shapes),
  so 3 seeds x 2 tasks is 3 layouts, not 6.
- Success requires the object to be released: still holding it inside the container
  when calling done counts as a failure.

### 4. The loop

*Article:* turn based. Nothing in the loop checks success; the model declares that it is
done; grading happens afterwards.

*Here:* `harness.run_episode`. Each turn: `agent.act()` sends the history and gets back one
`tool_use` block; the harness executes it, renders new images and returns them in a
`tool_result` (`agent.observe`). The episode ends when the model calls `done`, a budget runs
out, the model refuses, or the API errors. `sim.score` is called once, after the loop.

- Ours: one tool per turn is enforced with `disable_parallel_tool_use`. Forcing a tool call
  is not allowed on this model, so `tool_choice` is `auto` and a turn with no tool call is
  answered with a reminder (and still costs a turn).
- Difference: their grading was blind and done by people afterwards. Mine is an automatic
  ground-truth check, which is only possible because this is a simulator.

### 5. Safety and budget

*Article:* safety is text warnings from the harness ("you're driving into the floor"), not
hard limits. Budget is 20 minutes or 96 turns per episode. Low reasoning effort.

*Here:* the harness never rejects a command. `sim.py` executes what is possible and appends
a `WARNING:` sentence to the tool result when the hand stopped at the edge of its reach,
at the table, or at a per-call limit. The table being solid is physics, not a safety rule.

- Ours: the budget is 40 turns or 20 minutes (`run.py` defaults), smaller than theirs to
  keep cost down. Every tool result ends with `(Turn N of 40 used.)`.
- Same idea: `effort: low`. On Claude Opus 5.5 thinking cannot be switched off, so effort
  is the only depth control and is set explicitly (the default would be `medium`).

### 6. Logging

*Article:* publishes results and failure types; the logging itself is not described.

*Here:* every run gets a folder in `runs/` with `log.jsonl` (one line per turn: the action,
result text, warnings, token usage, cost estimate, the model's text and thinking summary,
and a ground-truth snapshot), every camera image as PNG, and `result.json`.

- Ours: `visible_px`, the number of pixels of each object visible in each camera, taken
  from an ID image drawn alongside the colour image. It is how I check afterwards whether
  the arm was hiding the object. The model never sees it.
- Ours: `thinking: {display: "summarized"}` so the log has a readable summary of the
  model's reasoning for failure analysis.

## Request settings (`agents.py`)

| setting | value | why |
|---|---|---|
| model | `claude-opus-5-5` | my choice; not a model from the article |
| thinking | adaptive, `display: "summarized"` | cannot be disabled on this model; summary is for the log |
| effort | `low` | the article ran at low reasoning effort |
| tool_choice | `auto` + `disable_parallel_tool_use` | one action per turn; forced tool choice returns 400 |
| tools | `strict: true` | arguments always match the schema |
| cache_control | top-level `ephemeral` | the history only grows, so the prefix is cached |
| server-side fallbacks | off | a silent switch to another model would contaminate the comparison |

## Results

Everything below is at effort `low` (as in the article) on sim v2, run 2026-12-05/06.
Final comparison: each model and setting run once per task on seeds 0-9, 20 rollouts per
row. Small samples: observations, not rates. Estimated API cost of every model rollout
on disk: $9.04.

| model | feedback | observation | success | failed, claimed success | failed, said it failed | failed, unsure or out of turns | mean turns | empty grasps |
|---|---|---|---|---|---|---|---|---|
| Opus 5.5 | v1 | RGB | 20/20 | 0 | 0 | 0 | 15.4 | 12 |
| Opus 5.5 | v1 | RGB + pixel-to-3D tool | 20/20 | 0 | 0 | 0 | 13.0 | 4 |
| Haiku 5.5 | v1 | RGB | 11/20 | 3 | 5 | 1 | 25.5 | 43 |
| Haiku 5.5 | v1 | RGB + pixel-to-3D tool | 12/20 | 2 | 5 | 1 | 26.9 | 57 |
| Haiku 5.5 | v2 | RGB | 11/20 | 3 | 6 | 0 | 21.9 | 26 |
| Haiku 5.5 | v2 | RGB + pixel-to-3D tool | 11/20 | 4 | 4 | 1 | 29.4 | 55 |

Feedback v1: a move that was stopped early still reported the commanded distance.
v2: it reports the distance actually moved (see `sim.FEEDBACK_VERSION`). Opus was run only
with v1; the fix was found after its runs and only Haiku was rerun.

What I take from it:

- **Opus succeeded every time; Haiku about 55-60% of the time, in every setting.** Neither
  the tool nor the feedback fix moved Haiku's success rate (11, 12, 11, 11 of 20).
- **Calling `done` is not claiming success.** In 20 of Haiku's 35 failures it called `done`
  with "I did not complete the task ...". My first version counted every `done` on a failed
  task as a false completion claim (34 of 80); reading the summaries, 12 are real false
  claims. `result.json`'s `false_completion` field still uses the old definition;
  `summarize.done_claim` reads the summary instead.
- **The tool fixes where to grasp, not how low.** With it, Haiku's misses were rarely off
  sideways (median 1.6 cm against 5.0 cm without) but nearly always too high (54 of 57 in
  v1): the tool returns the object's top surface, and Haiku kept closing there. Opus made
  the same mistake in 4 of its 20 tool runs, and each time the very next grasp worked.
  Same tool, different ability to use what it says.
- **For Opus the tool made the same work cheaper**: 13.0 turns instead of 15.4, empty
  grasps 4 instead of 12, released 1.8 cm from the container centre instead of 3.0,
  estimated $0.13 per rollout instead of $0.20.
- **The feedback fix is right but showed no effect here.** Haiku's false claims were 5 of
  40 with v1 and 7 of 40 with v2; that difference is noise at this size.
- **A stronger model avoided the ambiguous case rather than handling it.** Lowering a held
  object onto a container rim gives the same warning as reaching the container floor.
  Opus met this once in 46 rollouts and read it as "inside the box", just as Haiku did;
  it succeeded only because the block's centre was already over the opening.
- Haiku is about as fast per turn (about 3.5 s against 2.3-3.1 s) but takes 1.5-2 times
  as many turns and writes about twice as many tokens per turn; at its price a rollout
  still costs about $0.01-0.02.

Earlier runs, not in the comparison above: 6 first-batch Opus rollouts (seeds 0-2,
baseline), one of which was a real false completion claim (`block_into_box` seed 1: the
block left on the near rim, reported as inside); and one rollout on sim v1 scored a failure
because of the rim physics, listed as a grader bug.

Not observed in any rollout: the target fully hidden from both head cameras (so this
camera layout cannot test the "lost after occlusion" failure), any use of
`get_head_image_hires` or `rotate_base`.

The success rates here say the simulator is easy. They say nothing about how these models
would do on Pantograph's robot.

Full table: [RESULTS.md](RESULTS.md), generated by `summarize.py`. Failure categories follow the
four in the article (false completion claim, depth misjudgment, losing the object after
occlusion, impossible pose). The script gathers ground-truth evidence and suggests a
category; the final label is a judgment made by looking at the images and thinking
summaries, recorded in `attribution.json`.

The scripted oracle reads ground truth. It is a harness self-test and is never compared
with a model.
