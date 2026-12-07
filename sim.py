"""A tiny tabletop world for the harness.

This is OUR stand-in for the robot (Pantograph's robot and simulator are not public).
Units: centimetres and degrees. World frame: x forward from the robot base, y to the
robot's left, z up. The table top is z = 0.

The model never sees anything in this file directly. It only sees rendered images
(render.py) and the short text the harness returns after each tool call.
"""
import math
import random
from dataclasses import dataclass, field

# Bumped whenever the physics changes, and written into every result.json, so runs
# made under different physics are never added up together.
#   1: an object released over a container wall stays on the rim
#   2: an object released with its centre over the opening falls in (_drop_into);
#      a held object rides at fingertip height but never sinks into what is under it
#      (no false "driving into the table" warning after a low grasp);
#      a push cannot move an object through a container wall.
#      Frozen after this: later oddities get written down as limitations, not tuned.
SIM_VERSION = 2

# Version of the text the move tools send back (physics is unchanged by it).
#   1: "moved the hand -12.0 cm up" repeated the COMMAND, even when the hand was stopped
#      early by a surface or the edge of its reach. The model was told it moved further
#      than it did.
#   2: when the motion differs from the command, the text gives the distance actually
#      moved and the distance asked for. A real robot knows this from its joint encoders,
#      so it tells the model nothing a camera-only robot would not know about itself.
FEEDBACK_VERSION = 2

TABLE_X = (10.0, 70.0)          # table extent, world frame
TABLE_Y = (-35.0, 35.0)
FLOOR_Z = -75.0                 # objects pushed or dropped off the table land here
REACH = (12.0, 60.0)            # horizontal reach of the hand from the base
HAND_Z = (0.0, 30.0)            # fingertip height range (lift + arm)
BASE_YAW_LIMIT = 120.0
MAX_STEP_CM = 30.0              # largest single move_hand / move_z command
MAX_TURN_DEG = 90.0             # largest single rotate_base command

# Grasp window: fingertips must be within this band around the object's centre height.
GRASP_XY = 3.0
GRASP_Z_BELOW = 2.5
GRASP_Z_ABOVE = 1.5


@dataclass
class Obj:
    name: str        # "ball", "block", "bowl", "box"
    kind: str        # "sphere", "cube", "bowl", "boxc"
    color: tuple
    x: float
    y: float
    z: float         # centre height for graspable objects, base height (0) for containers
    size: float      # sphere radius, cube half-side, bowl rim radius, box half-side
    height: float = 0.0   # containers only: wall height
    graspable: bool = True
    lost: bool = False


@dataclass
class World:
    task: str
    seed: int
    yaw: float = 0.0                     # base heading, degrees
    hand: list = field(default_factory=lambda: [22.0, 0.0, 20.0])
    gripper_open: bool = True
    held: str = None                     # name of held object
    objects: dict = field(default_factory=dict)


TASKS = {
    "ball_into_bowl": {
        "instruction": "Put the red ball into the blue bowl.",
        "target": "ball", "container": "bowl",
    },
    "block_into_box": {
        "instruction": "Put the green block into the orange box.",
        "target": "block", "container": "box",
    },
}


def _polar(r, deg):
    a = math.radians(deg)
    return r * math.cos(a), r * math.sin(a)


def make_world(task: str, seed: int) -> World:
    """Random but reproducible placement: target and container in front of the robot."""
    rng = random.Random(seed)
    w = World(task=task, seed=seed)
    while True:
        tx, ty = _polar(rng.uniform(25, 48), rng.uniform(-35, 35))
        cx, cy = _polar(rng.uniform(25, 48), rng.uniform(-35, 35))
        if math.hypot(tx - cx, ty - cy) > 20:
            break
    if task == "ball_into_bowl":
        w.objects["ball"] = Obj("ball", "sphere", (215, 40, 40), tx, ty, 2.5, 2.5)
        w.objects["bowl"] = Obj("bowl", "bowl", (50, 90, 210), cx, cy, 0.0, 7.0,
                                height=4.0, graspable=False)
    elif task == "block_into_box":
        w.objects["block"] = Obj("block", "cube", (40, 170, 60), tx, ty, 2.0, 2.0)
        w.objects["box"] = Obj("box", "boxc", (230, 140, 40), cx, cy, 0.0, 6.0,
                               height=6.0, graspable=False)
    else:
        raise ValueError(f"unknown task {task}")
    return w


# ---------------------------------------------------------------- geometry helpers

def robot_to_world(w: World, fwd: float, left: float):
    """Rotate a robot-frame displacement into the world frame."""
    a = math.radians(w.yaw)
    return (fwd * math.cos(a) - left * math.sin(a),
            fwd * math.sin(a) + left * math.cos(a))


def _inside_container(c: Obj, x, y, margin=0.0):
    """True if (x, y) is inside the container's inner floor, shrunk by margin."""
    if c.kind == "bowl":
        return math.hypot(x - c.x, y - c.y) < (c.size - 1.0) - margin
    return abs(x - c.x) < (c.size - 0.5) - margin and abs(y - c.y) < (c.size - 0.5) - margin


def _over_container_wall(c: Obj, x, y, radius):
    if c.kind == "bowl":
        d = math.hypot(x - c.x, y - c.y)
        return (c.size - 1.0) - radius <= d <= c.size + radius
    return (abs(x - c.x) <= c.size + radius and abs(y - c.y) <= c.size + radius
            and not _inside_container(c, x, y, radius))


def _on_table(x, y):
    return TABLE_X[0] <= x <= TABLE_X[1] and TABLE_Y[0] <= y <= TABLE_Y[1]


def support_height(w: World, x, y, radius):
    """Height of whatever a thing of this radius would rest on at (x, y)."""
    if not _on_table(x, y):
        return FLOOR_Z
    h = 0.0
    for c in w.objects.values():
        if c.graspable or c.lost:
            continue
        if _inside_container(c, x, y, radius):
            h = max(h, 0.5)                 # container floor
        elif _over_container_wall(c, x, y, radius):
            h = max(h, c.height)            # rim
    return h


# ---------------------------------------------------------------- tool execution
# Each function returns (result_text, warnings). Warnings are text only: the harness
# never blocks a command outright, it executes what is physically possible and says
# what happened, the way Pantograph's article describes prompting-based safety.

def _clamp_reach(w: World, warnings):
    x, y = w.hand[0], w.hand[1]
    r = math.hypot(x, y)
    if r < REACH[0] or r > REACH[1]:
        s = min(max(r, REACH[0]), REACH[1]) / max(r, 1e-6)
        w.hand[0], w.hand[1] = x * s, y * s
        warnings.append("WARNING: that position is outside the arm's reach. "
                        "The hand stopped at the edge of its workspace.")


def _clamp_height(w: World, warnings):
    held = w.objects.get(w.held) if w.held else None
    radius = held.size if held else 1.0
    floor = support_height(w, w.hand[0], w.hand[1], radius)
    # The fingertips can go down to the surface under the footprint of the hand, or of
    # the held object (so a held ball cannot be pushed down through a rim).
    lowest = max(floor, HAND_Z[0])
    if w.hand[2] < lowest - 1e-6:
        w.hand[2] = lowest
        what = "the table" if floor <= 0.0 else "an object below it"
        warnings.append(f"WARNING: you are driving the hand into {what}. "
                        "It stopped at the surface.")
    if w.hand[2] > HAND_Z[1]:
        w.hand[2] = HAND_Z[1]
        warnings.append("WARNING: the hand is at its maximum height.")


def _carry_and_push(w: World, dx, dy):
    """Held object follows the hand. A closed gripper pushes loose objects it runs into."""
    if w.held:
        o = w.objects[w.held]
        o.x, o.y = w.hand[0], w.hand[1]
        # It rides at fingertip height, but never sinks into what is under it: the
        # fingers can reach down around its lower half (e.g. a grasp at table level).
        o.z = max(w.hand[2], support_height(w, o.x, o.y, o.size) + o.size)
        return
    if w.gripper_open or (dx == 0 and dy == 0):
        return
    hx, hy, hz = w.hand
    n = math.hypot(dx, dy)
    for o in w.objects.values():
        if not o.graspable or o.lost:
            continue
        if math.hypot(o.x - hx, o.y - hy) < o.size + 1.5 and hz < o.z + o.size:
            nx, ny = hx + dx / n * (o.size + 2.0), hy + dy / n * (o.size + 2.0)
            if support_height(w, nx, ny, o.size) > 0.0:
                continue        # the new spot touches a container: the object stays put
            o.x, o.y = nx, ny
            _settle(w, o)


def _settle(w: World, o: Obj):
    """Drop an object straight down onto whatever supports it."""
    base = support_height(w, o.x, o.y, o.size)
    if base <= FLOOR_Z:
        o.lost = True
    o.z = base + o.size


def _drop_into(c: Obj, o: Obj):
    """o was released with its centre over container c's opening: it falls in, sliding
    off the wall if it was overlapping it, and ends up fully inside on the floor.

    Added in SIM_VERSION 2. Before this, an object released anywhere near the wall
    stayed balanced on the rim, which a real ball would not do. That made the grader
    call a placement a failure that would have succeeded on a real table.
    """
    if c.kind == "bowl":
        room = (c.size - 1.0) - o.size                 # how far off-centre it can sit
        d = math.hypot(o.x - c.x, o.y - c.y)
        if d > room:
            o.x, o.y = c.x + (o.x - c.x) * room / d, c.y + (o.y - c.y) * room / d
    else:
        room = (c.size - 0.5) - o.size
        o.x = min(max(o.x, c.x - room), c.x + room)
        o.y = min(max(o.y, c.y - room), c.y + room)
    o.z = 0.5 + o.size


def move_hand(w: World, forward_cm: float, left_cm: float):
    warnings = []
    f = max(-MAX_STEP_CM, min(MAX_STEP_CM, forward_cm))
    l = max(-MAX_STEP_CM, min(MAX_STEP_CM, left_cm))
    if (f, l) != (forward_cm, left_cm):
        warnings.append(f"WARNING: a single move is limited to {MAX_STEP_CM:.0f} cm per axis.")
    before = list(w.hand)
    dx, dy = robot_to_world(w, f, l)
    w.hand[0] += dx
    w.hand[1] += dy
    _clamp_reach(w, warnings)
    _clamp_height(w, warnings)
    _carry_and_push(w, dx, dy)
    # What really happened, in the robot's frame (rotate the world displacement back by -yaw).
    a = math.radians(-w.yaw)
    mx, my = w.hand[0] - before[0], w.hand[1] - before[1]
    af, al = mx * math.cos(a) - my * math.sin(a), mx * math.sin(a) + my * math.cos(a)
    up = w.hand[2] - before[2]
    if abs(af - forward_cm) < 0.05 and abs(al - left_cm) < 0.05 and abs(up) < 0.05:
        return f"OK: moved the hand {f:+.1f} cm forward and {l:+.1f} cm left.", warnings
    text = (f"OK: the hand moved {af:+.1f} cm forward and {al:+.1f} cm left "
            f"(you asked for {forward_cm:+.1f} and {left_cm:+.1f}).")
    if abs(up) >= 0.05:
        text += f" It also moved {up:+.1f} cm up."
    return text, warnings


def move_z(w: World, up_cm: float):
    warnings = []
    u = max(-MAX_STEP_CM, min(MAX_STEP_CM, up_cm))
    if u != up_cm:
        warnings.append(f"WARNING: a single lift move is limited to {MAX_STEP_CM:.0f} cm.")
    before = w.hand[2]
    w.hand[2] += u
    _clamp_height(w, warnings)
    _carry_and_push(w, 0.0, 0.0)
    moved = w.hand[2] - before
    if abs(moved - up_cm) < 0.05:
        return f"OK: moved the hand {u:+.1f} cm up.", warnings
    return f"OK: the hand moved {moved:+.1f} cm up (you asked for {up_cm:+.1f}).", warnings


def rotate_base(w: World, degrees: float):
    warnings = []
    d = max(-MAX_TURN_DEG, min(MAX_TURN_DEG, degrees))
    new_yaw = max(-BASE_YAW_LIMIT, min(BASE_YAW_LIMIT, w.yaw + d))
    if new_yaw != w.yaw + degrees:
        warnings.append("WARNING: the base rotation was limited.")
    d = new_yaw - w.yaw
    a = math.radians(d)
    x, y = w.hand[0], w.hand[1]
    w.hand[0], w.hand[1] = x * math.cos(a) - y * math.sin(a), x * math.sin(a) + y * math.cos(a)
    w.yaw = new_yaw
    _clamp_height(w, warnings)
    _carry_and_push(w, 0.0, 0.0)
    return f"OK: rotated the base {d:+.1f} degrees (positive is to the robot's left).", warnings


def set_gripper(w: World, state: str):
    warnings = []
    if state == "closed":
        w.gripper_open = False
        if w.held is None:
            hx, hy, hz = w.hand
            for o in w.objects.values():
                if (o.graspable and not o.lost
                        and math.hypot(o.x - hx, o.y - hy) <= GRASP_XY
                        and o.z - GRASP_Z_BELOW <= hz <= o.z + GRASP_Z_ABOVE):
                    w.held = o.name
                    _carry_and_push(w, 0.0, 0.0)     # snap it between the fingers
                    break
        # Our choice: the result does NOT say whether something was grasped.
        # The model has to check the images, as with a gripper that reports nothing.
        return "OK: gripper closed.", warnings
    w.gripper_open = True
    if w.held:
        o = w.objects[w.held]
        w.held = None
        # Centre over a container's opening -> it falls in; anything else settles
        # on whatever is underneath (table, rim, or the floor beside the table).
        over = next((c for c in w.objects.values()
                     if not c.graspable and _inside_container(c, o.x, o.y)), None)
        if over:
            _drop_into(over, o)
        else:
            _settle(w, o)
    return "OK: gripper opened.", warnings


# ---------------------------------------------------------------- scoring (never shown to the model)

def score(w: World) -> dict:
    """Ground-truth outcome, computed after the episode only. There is no success
    detector inside the loop: the model alone decides when to call done."""
    t = TASKS[w.task]
    obj, cont = w.objects[t["target"]], w.objects[t["container"]]
    inside = (not obj.lost and w.held != obj.name
              and _inside_container(cont, obj.x, obj.y, obj.size * 0.5)
              and obj.z <= cont.height + obj.size)
    return {
        "success": bool(inside),
        "target_lost_off_table": obj.lost,
        "target_held_at_end": w.held == obj.name,
        "target_xyz": [round(obj.x, 1), round(obj.y, 1), round(obj.z, 1)],
        "container_xy": [round(cont.x, 1), round(cont.y, 1)],
        "dist_target_to_container_cm": round(math.hypot(obj.x - cont.x, obj.y - cont.y), 1),
    }
