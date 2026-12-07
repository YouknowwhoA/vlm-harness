"""Camera images for the model: the only observation it gets.

Three cameras, as in Pantograph's benchmark (they use 3 x 480p; their exact mounting is
not public, so this layout is OUR choice):
  head_left, head_right : a stereo pair on the robot's head, behind and above the arm,
                          looking down at the table. The arm can block their view.
  wrist                 : on the wrist, looking down past the fingertips.

Rendering is a plain pinhole projection drawn with Pillow, painter's algorithm
(far things first). Alongside each colour image we draw an ID image with the same
polygons, which lets the LOG record how many pixels of the target were visible
(used afterwards to judge occlusion failures; never shown to the model).
"""
import math
from PIL import Image, ImageDraw

import sim

W, H = 640, 480
BG = (120, 120, 125)          # floor
TABLE = (205, 185, 150)
ARM = (70, 70, 80)
FINGER = (40, 40, 45)
ID = {"ball": 1, "block": 2, "bowl": 3, "box": 4, "robot": 10, "table": 20}


class Camera:
    def __init__(self, name, pos, yaw_deg, pitch_deg, hfov_deg, w=W, h=H):
        self.name, self.p, self.w, self.h = name, pos, w, h
        y, p = math.radians(yaw_deg), math.radians(pitch_deg)
        self.fwd = (math.cos(p) * math.cos(y), math.cos(p) * math.sin(y), -math.sin(p))
        self.right = (math.sin(y), -math.cos(y), 0.0)
        r, f = self.right, self.fwd
        self.up = (r[1] * f[2] - r[2] * f[1], r[2] * f[0] - r[0] * f[2], r[0] * f[1] - r[1] * f[0])
        self.f = (w / 2) / math.tan(math.radians(hfov_deg) / 2)

    def depth(self, P):
        d = [P[i] - self.p[i] for i in range(3)]
        return sum(d[i] * self.fwd[i] for i in range(3))

    def project(self, P):
        """World point -> (u, v, depth); None if behind the camera."""
        d = [P[i] - self.p[i] for i in range(3)]
        zc = sum(d[i] * self.fwd[i] for i in range(3))
        if zc < 0.5:
            return None
        xc = sum(d[i] * self.right[i] for i in range(3))
        yc = sum(d[i] * self.up[i] for i in range(3))
        return (self.w / 2 + self.f * xc / zc, self.h / 2 - self.f * yc / zc, zc)

    def ray(self, u, v):
        """Direction (world frame, not normalised) of the ray through pixel (u, v):
        the inverse of project()."""
        a, b = (u - self.w / 2) / self.f, (self.h / 2 - v) / self.f
        return tuple(self.fwd[i] + a * self.right[i] + b * self.up[i] for i in range(3))


def cameras(w: sim.World, hires=False):
    """Cameras move with the base (yaw) and the wrist camera with the hand."""
    def rb(fwd, left, z):   # robot-frame point -> world
        dx, dy = sim.robot_to_world(w, fwd, left)
        return (dx, dy, z)
    scale = 2 if hires else 1
    cams = [
        Camera("head_left", rb(-10, 6, 55), w.yaw, 45, 75, W * scale, H * scale),
        Camera("head_right", rb(-10, -6, 55), w.yaw, 45, 75, W * scale, H * scale),
    ]
    if not hires:
        hx, hy, hz = w.hand
        bx, by = sim.robot_to_world(w, -6, 0)
        cams.append(Camera("wrist", (hx + bx, hy + by, hz + 16), w.yaw, 70, 70))
    return cams


def _shade(color, k):
    return tuple(max(0, min(255, int(c * k))) for c in color)


def _ring(cx, cy, z, r, n=24):
    return [(cx + r * math.cos(2 * math.pi * i / n), cy + r * math.sin(2 * math.pi * i / n), z)
            for i in range(n)]


def _box_faces(cx, cy, cz, hx, hy, hz, yaw):
    """Eight corners of an oriented box -> six quads (list of 4 world points each)."""
    a = math.radians(yaw)
    ca, sa = math.cos(a), math.sin(a)
    def corner(i, j, k):
        lx, ly = i * hx, j * hy
        return (cx + lx * ca - ly * sa, cy + lx * sa + ly * ca, cz + k * hz)
    c = {(i, j, k): corner(i, j, k) for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)}
    return [
        [c[(-1, -1, 1)], c[(1, -1, 1)], c[(1, 1, 1)], c[(-1, 1, 1)]],      # top
        [c[(-1, -1, -1)], c[(1, -1, -1)], c[(1, 1, -1)], c[(-1, 1, -1)]],  # bottom
        [c[(1, -1, -1)], c[(1, 1, -1)], c[(1, 1, 1)], c[(1, -1, 1)]],
        [c[(-1, -1, -1)], c[(-1, 1, -1)], c[(-1, 1, 1)], c[(-1, -1, 1)]],
        [c[(-1, 1, -1)], c[(1, 1, -1)], c[(1, 1, 1)], c[(-1, 1, 1)]],
        [c[(-1, -1, -1)], c[(1, -1, -1)], c[(1, -1, 1)], c[(-1, -1, 1)]],
    ]


def _primitives(w: sim.World):
    """Everything to draw, as (kind, data, color, id). Kinds: poly, sphere, segment."""
    prims = []
    # shadows: a dark disc on the table under each object and under the hand
    for o in w.objects.values():
        if not o.lost and o.graspable and sim._on_table(o.x, o.y):
            prims.append(("shadow", _ring(o.x, o.y, 0.02, o.size * 0.9, 16), _shade(TABLE, 0.7), ID["table"]))
    if sim._on_table(w.hand[0], w.hand[1]):
        prims.append(("shadow", _ring(w.hand[0], w.hand[1], 0.02, 2.5, 16), _shade(TABLE, 0.78), ID["table"]))

    for o in w.objects.values():
        oid = ID[o.name]
        if o.kind == "sphere":
            prims.append(("sphere", (o.x, o.y, o.z, o.size), o.color, oid))
        elif o.kind == "cube":
            for i, f in enumerate(_box_faces(o.x, o.y, o.z, o.size, o.size, o.size, 0)):
                prims.append(("poly", f, _shade(o.color, [1.15, 0.6, 0.85, 0.75, 0.95, 0.7][i]), oid))
        elif o.kind == "bowl":
            top, bot = _ring(o.x, o.y, o.height, o.size), _ring(o.x, o.y, 0.0, o.size - 2.0)
            prims.append(("poly", _ring(o.x, o.y, 0.5, o.size - 2.0), _shade(o.color, 0.55), oid))
            n = len(top)
            for i in range(n):
                j = (i + 1) % n
                k = 0.7 + 0.3 * math.cos(2 * math.pi * i / n)
                prims.append(("poly", [bot[i], bot[j], top[j], top[i]], _shade(o.color, k), oid))
        elif o.kind == "boxc":
            s, h = o.size, o.height
            prims.append(("poly", [(o.x - s, o.y - s, 0.5), (o.x + s, o.y - s, 0.5),
                                   (o.x + s, o.y + s, 0.5), (o.x - s, o.y + s, 0.5)],
                          _shade(o.color, 0.55), oid))
            corners = [(o.x - s, o.y - s), (o.x + s, o.y - s), (o.x + s, o.y + s), (o.x - s, o.y + s)]
            for i in range(4):
                (x0, y0), (x1, y1) = corners[i], corners[(i + 1) % 4]
                prims.append(("poly", [(x0, y0, 0), (x1, y1, 0), (x1, y1, h), (x0, y0, h)],
                              _shade(o.color, [0.8, 1.0, 0.85, 0.7][i]), oid))

    # robot: arm from a shoulder on the lift to the wrist, then the two fingers
    hx, hy, hz = w.hand
    sx, sy = sim.robot_to_world(w, 4, -14)          # right shoulder, on the lift
    shoulder, wrist = (sx, sy, 28.0), (hx, hy, hz + 8.0)
    elbow = ((shoulder[0] + wrist[0]) / 2, (shoulder[1] + wrist[1]) / 2 - 0.0,
             max(shoulder[2], wrist[2]) + 6.0)
    prims.append(("segment", (shoulder, elbow, 3.5), ARM, ID["robot"]))
    prims.append(("segment", (elbow, wrist, 3.0), ARM, ID["robot"]))
    held = w.objects.get(w.held) if w.held else None
    gap = (held.size * 2 + 0.6) if held else (8.0 if w.gripper_open else 1.0)
    lx, ly = sim.robot_to_world(w, 0, 1)   # robot-left unit vector
    for side in (-1, 1):
        cx, cy = hx + side * lx * (gap / 2 + 0.5), hy + side * ly * (gap / 2 + 0.5)
        for f in _box_faces(cx, cy, hz + 3.0, 0.8, 0.5, 3.0, w.yaw):
            prims.append(("poly", f, FINGER, ID["robot"]))
    for f in _box_faces(hx, hy, hz + 6.5, 1.2, gap / 2 + 1.0, 0.5, w.yaw):
        prims.append(("poly", f, ARM, ID["robot"]))
    return prims


def _depth_of(cam, prim):
    kind, data = prim[0], prim[1]
    if kind == "sphere":
        return cam.depth(data[:3])
    if kind == "segment":
        a, b, _ = data
        return cam.depth(((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2))
    return sum(cam.depth(p) for p in data) / len(data)


def render(w: sim.World, cam: Camera):
    """Return (colour image, {object name: visible pixel count}, surface data).

    Surface data is (ids, surf, drawn): `drawn` lists the shapes in drawing order and
    `surf` holds, for each pixel, 1 + the index of the shape visible there. locate()
    uses it to answer "what 3D point is at this pixel", like a depth camera would.
    """
    img = Image.new("RGB", (cam.w, cam.h), BG)
    ids = Image.new("L", (cam.w, cam.h), 0)
    surf = Image.new("I", (cam.w, cam.h), 0)
    d, di, ds = ImageDraw.Draw(img), ImageDraw.Draw(ids), ImageDraw.Draw(surf)
    drawn = []

    def poly(points3d, color, oid):
        pts = [cam.project(p) for p in points3d]
        if any(p is None for p in pts):
            return
        xy = [(p[0], p[1]) for p in pts]
        d.polygon(xy, fill=color)
        di.polygon(xy, fill=oid)
        drawn.append(("poly", points3d))
        ds.polygon(xy, fill=len(drawn))

    # objects that fell to the floor are below the table: draw them first
    prims = _primitives(w)
    table = [(sim.TABLE_X[0], sim.TABLE_Y[0], 0), (sim.TABLE_X[1], sim.TABLE_Y[0], 0),
             (sim.TABLE_X[1], sim.TABLE_Y[1], 0), (sim.TABLE_X[0], sim.TABLE_Y[1], 0)]
    poly(table, TABLE, ID["table"])
    shadows = [p for p in prims if p[0] == "shadow"]
    for _, pts, color, oid in shadows:
        poly(pts, color, oid)
    rest = [p for p in prims if p[0] != "shadow"]
    rest.sort(key=lambda p: -_depth_of(cam, p))   # far first

    for kind, data, color, oid in rest:
        if kind == "poly":
            poly(data, color, oid)
        elif kind == "sphere":
            x, y, z, r = data
            c = cam.project((x, y, z))
            if c is None:
                continue
            rad = cam.f * r / c[2]
            box = [c[0] - rad, c[1] - rad, c[0] + rad, c[1] + rad]
            d.ellipse(box, fill=_shade(color, 0.8))
            hl = [c[0] - rad * 0.75, c[1] - rad * 0.8, c[0] + rad * 0.45, c[1] + rad * 0.4]
            d.ellipse(hl, fill=color)
            di.ellipse(box, fill=oid)
            drawn.append(("sphere", data))
            ds.ellipse(box, fill=len(drawn))
        elif kind == "segment":
            if cam.name == "wrist":      # the forearm is behind the wrist camera
                continue
            a, b, thick = data
            pa, pb = cam.project(a), cam.project(b)
            if pa is None or pb is None:
                continue
            wid = max(1, int(cam.f * thick / ((pa[2] + pb[2]) / 2)))
            for dd, col in ((d, color), (di, oid)):
                dd.line([(pa[0], pa[1]), (pb[0], pb[1])], fill=col, width=wid)
                for p in (pa, pb):
                    rr = wid / 2
                    dd.ellipse([p[0] - rr, p[1] - rr, p[0] + rr, p[1] + rr], fill=col)

    d.text((8, 6), cam.name, fill=(255, 255, 255))
    hist = ids.histogram()
    visible = {name: hist[i] for name, i in ID.items() if name in w.objects}
    return img, visible, (ids, surf, drawn)


def locate(w: sim.World, cam_name: str, u: int, v: int):
    """Stand-in for a depth camera: the 3D world point of the surface seen at pixel
    (u, v) of one camera. Returns (kind, point, object name):
        ("point", (x, y, z), "ball" | "table" | ...)   a surface in the scene
        ("robot", None, "robot")                       the arm or gripper is in the way
        ("nothing", None, None)                        off the table

    The object name is for the log only. The depth is exact; a real sensor is noisy.
    """
    cam = next(c for c in cameras(w) if c.name == cam_name)
    _, _, (ids, surf, drawn) = render(w, cam)
    oid = ids.getpixel((u, v))
    if oid == ID["robot"]:
        return "robot", None, "robot"
    k = surf.getpixel((u, v))
    if k == 0:
        return "nothing", None, None
    kind, data = drawn[k - 1]
    o, r = cam.p, cam.ray(u + 0.5, v + 0.5)           # ray through the pixel centre
    dot = lambda a, b: sum(a[i] * b[i] for i in range(3))
    if kind == "sphere":
        c, rad = data[:3], data[3]
        oc = [o[i] - c[i] for i in range(3)]
        a, b = dot(r, r), dot(oc, r)
        disc = b * b - a * (dot(oc, oc) - rad * rad)
        t = (-b - math.sqrt(disc)) / a if disc > 0 else -b / a    # edge pixel: closest approach
    else:
        # A flat polygon: intersect the ray with the plane through its first three corners.
        p0, p1, p2 = data[0], data[1], data[2]
        e1, e2 = [p1[i] - p0[i] for i in range(3)], [p2[i] - p0[i] for i in range(3)]
        n = (e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0])
        denom = dot(n, r)
        if abs(denom) < 1e-9:
            return "nothing", None, None
        t = dot(n, [p0[i] - o[i] for i in range(3)]) / denom
    name = next((n_ for n_, i in ID.items() if i == oid), None)
    return "point", tuple(o[i] + t * r[i] for i in range(3)), name


def render_all(w: sim.World, hires=False):
    """All cameras -> ({name: image}, {name: {object: visible pixels}})."""
    images, vis = {}, {}
    for cam in cameras(w, hires):
        images[cam.name], vis[cam.name], _ = render(w, cam)
    return images, vis
