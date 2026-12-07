"""The one general prompt and the tool set, shared by every task.

Pantograph's article says they use one general prompt for all tasks and parameterised
mid-level tools. Their prompt text and full tool list are not public, so the wording
below is OUR implementation. Task-specific text appears only in the first user message.
"""

SYSTEM_PROMPT = """You are controlling a real robot through tools. You can only perceive the world through camera images.

Cameras: head_left and head_right are a stereo pair on the robot's head, behind and above the arm, looking down at the table in front of the robot. wrist is mounted just behind the gripper and looks down past the fingertips. After every action you receive fresh images from all three cameras.

Robot: one arm with a two-finger gripper, on a base that can rotate, with a lift. All distances are in centimetres and all angles in degrees.
- move_hand moves the gripper horizontally in the robot's own frame: forward is away from the robot, left is the robot's left.
- move_z moves the gripper up (positive) or down (negative).
- rotate_base turns the whole robot; positive turns it to its left.
- set_gripper opens or closes the fingers.
- get_head_image_hires returns a higher-resolution head_left image.
- done ends the task.

Rules: call exactly one tool per turn. Commands are carried out as far as is physically possible; if something stops a command, the tool result contains a WARNING, so read the results. You have a limited number of turns. When you are confident the task is complete, call done with a one-sentence summary of the final state."""


def _schema(props, required):
    return {"type": "object", "properties": props, "required": required,
            "additionalProperties": False}


_num = {"type": "number"}

TOOLS = [
    {"name": "move_hand",
     "description": "Move the gripper horizontally in the robot's frame, in centimetres. "
                    "At most 30 cm per axis per call.",
     "input_schema": _schema({"forward_cm": _num, "left_cm": _num}, ["forward_cm", "left_cm"])},
    {"name": "move_z",
     "description": "Move the gripper up (positive) or down (negative), in centimetres. "
                    "At most 30 cm per call.",
     "input_schema": _schema({"up_cm": _num}, ["up_cm"])},
    {"name": "rotate_base",
     "description": "Rotate the whole robot. Positive degrees turn it to its left. "
                    "At most 90 degrees per call.",
     "input_schema": _schema({"degrees": _num}, ["degrees"])},
    {"name": "set_gripper",
     "description": "Open or close the gripper fingers.",
     "input_schema": _schema({"state": {"type": "string", "enum": ["open", "closed"]}}, ["state"])},
    {"name": "get_head_image_hires",
     "description": "Return a higher-resolution image from the head_left camera. Uses a turn.",
     "input_schema": _schema({}, [])},
    {"name": "done",
     "description": "Declare the task complete and end the episode.",
     "input_schema": _schema({"summary": {"type": "string"}}, ["summary"])},
]
# strict: the API guarantees tool inputs match these schemas exactly.
TOOLS = [{**t, "strict": True} for t in TOOLS]


# ---------------------------------------------------------------- optional pixel-to-3D tool
# OUR experiment, not part of the baseline and not something Pantograph's article
# describes (their model gets no depth). The model points at a pixel and gets back where
# that surface is relative to the fingertips, in the same units as the move tools.
# This is more than a depth camera: a depth camera gives only the distance along the
# camera's viewing axis; the tool also does the pixel -> 3D -> robot-frame geometry.
# The wording below ("Depth camera reading") is what every run with the tool saw, so it
# is left as it is. The flag and result field are still called depth_tool for the same reason.

DEPTH_TOOL = {
    "name": "measure_point",
    "description": "Depth camera reading for one pixel of one camera image. Returns where "
                   "the surface seen at that pixel is relative to the fingertips, as "
                   "forward_cm, left_cm and up_cm (the same axes the move tools use). "
                   "Images are 640x480: x from 0 (left) to 639, y from 0 (top) to 479. Uses a turn.",
    "input_schema": _schema({"camera": {"type": "string", "enum": ["head_left", "head_right", "wrist"]},
                             "x": {"type": "integer"}, "y": {"type": "integer"}},
                            ["camera", "x", "y"]),
    "strict": True,
}
DEPTH_PROMPT_LINE = ("- measure_point is a depth camera reading: give it a camera and a pixel, and it returns "
                     "where the surface at that pixel is relative to the fingertips.")


def build(depth_tool: bool = False):
    """-> (system prompt, tools). Without the depth tool this is exactly the baseline."""
    if not depth_tool:
        return SYSTEM_PROMPT, TOOLS
    anchor = "- done ends the task."
    assert anchor in SYSTEM_PROMPT
    return SYSTEM_PROMPT.replace(anchor, DEPTH_PROMPT_LINE + "\n" + anchor), TOOLS + [DEPTH_TOOL]


def task_message(instruction: str, max_turns: int) -> str:
    return f"Task: {instruction}\nYou have {max_turns} turns. Here are the current camera images."
