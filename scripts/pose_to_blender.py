"""Turns poses/<name>.json (2D, already corrected) into a 3D animation of the character in the .blend.

Runs INSIDE Blender, with the .blend open:
  - via MCP / Blender's Python console:
        import runpy, sys
        sys.argv = ["pose_to_blender.py", "refs/Ryu-hadoken.webp"]
        g = runpy.run_path(r"<project>/scripts/pose_to_blender.py", run_name="__main__")
        g["REPORT"]   # per-frame summary
  - from the command line:  blender AnimationTest.blend --background --python scripts/pose_to_blender.py -- refs/Ryu-hadoken.webp
    (in background mode it saves the .blend when done)

Rig: .env BLENDER_ARMATURE (object) and RIG_PROFILE (json). The profile has
  "bones":    which bone of the model fills each role (defaults to the Unreal mannequin's names);
              edit it only if a new model names its bones differently.
  "measures": body lengths, widths and radii measured on the model. They are recomputed automatically when
              the model's signature changes (bones, rest positions, vertices) or if they don't exist.

What it does:
  1. 2D -> 3D: each bone has the model's length; if it looks shorter in 2D, the difference is
     depth (±sqrt(L² - l²)). Each bone's px->m scale is calibrated on the frame where it looks
     longest. The torso is oriented by the shoulder/hip width (consistent L/R = front or
     back view) and the nose (left/right). Each limb's depth sign is chosen respecting the
     anatomical hinge, the sagittal plane, continuity with the previous frame and the body's
     volume (not going into the torso or through the twin limb).
  2. Rotates the bones (no IK) so they point the same way as the sprite's; the pelvis is also translated
     (root motion). The feet touch the floor on frame 1.
  3. Hands per frame: "fist", "open", "cup" or "push" (fingers) + back-of-hand normal ("hand_<side>_dorsum" in the
     JSON, from corrections.json "dorsum") to orient the palm; the twist is split between the forearm
     (dorsum relative to the elbow tip within FOREARM, twist bones) and the wrist (WRIST, reported).
     Elbow tip / kneecap ("elbow_<side>_dir", "knee_<side>_dir", from corrections.json "elbow"/"knee"):
     choose the depth of the elbow/knee and, with the limb nearly straight, which way the joint faces.
  4. Saves everything as the action "<name>" (quaternions, 1 key per frame) and sets the frame range.
  5. Creates/updates the plane "Ref_<name>" with the sprite (temp/<name>/src_NN.png) behind the model.
  6. REPORT: per frame, torso orientation, chosen signs, collisions (cm) and 2D angular error.

Corrections in corrections.json["<name>"]["pose3d"] (frame keys accept ranges "7-12"):
  {"facing": "left"|"right",                          # default when the nose doesn't make it clear
   "widths": {"shoulder": 0.75, "hip": 0.40},         # front-view width / the character's leg length
   "hands":  {"<frames>": "fist"|"open"|"cup"|"push" | {"r": ..., "l": ...}},   # default "fist"
             # hand in line with the forearm; push: palm forward, fingers up/down (hadouken)
   "frames": {"<frames>": {"facing": ..., "yaw_chest": deg, "yaw_pelvis": deg,
                           "depth": {"elbow_r": 1|-1, "wrist_r": ..., "knee_l": ..., "ankle_l": ...}}}}
  yaw: 0 = facing the camera, 90 = facing screen left, -90 = right, 180 = back to the camera.
  depth +1 = the joint ends up farther from the camera than the previous one in its chain.
"""
import hashlib, importlib, json, math, sys
from pathlib import Path

import bpy
from mathutils import Matrix, Quaternion, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
import extract_pose  # noqa: E402
importlib.reload(extract_pose)  # Blender stays open: re-read .env on every run
ENV, cfg_path = extract_pose.ENV, extract_pose.cfg_path

# OpenPose 18
NOSE, NECK, RSHO, RELB, RWRI, LSHO, LELB, LWRI, RHIP, RKNE, RANK, LHIP, LKNE, LANK = range(14)
UP = Vector((0, 0, 1))
REF_DEPTH = 0.8  # m behind the model for the sprite plane
PROTRACTION = 30  # max degrees the clavicle brings the shoulder forward (arm forward or across the body)
CLAV_ELEV = (-10, 30)  # clavicle: depression / elevation (degrees); matches the sprite's shoulder height difference
TWIST_LIMIT = {"arm": 90, "leg": 50}  # max rotation of the humerus / femur about its axis (anatomical range)


# Range of motion (ROM). Shoulder/hip: max elevation of the segment (degrees from "hanging")
# by horizontal direction φ relative to the torso: 0 = outward, +90 = forward, -90 = backward,
# ±180 = across toward the opposite side. Linear interpolation between points.
ROM_SHOULDER = [(-180, 30), (-120, 45), (-90, 60), (-60, 120), (0, 180), (90, 180), (135, 160), (180, 70)]
ROM_HIP = [(-180, 20), (-90, 30), (-45, 40), (0, 50), (45, 90), (90, 125), (135, 90), (180, 30)]
FLEX_MAX = 150  # elbow / knee: max flexion (bending backwards is measured as an impossible rotation of the upper bone)
ROM_COST = 0.2  # cost per degree out of range (30° = 6)
YAW_SEARCH = (0, -15, 15, -30, 30)  # variants (degrees) of the estimated chest orientation that are tried
YAW_COST = 0.05  # cost per degree of moving away from the estimated orientation (30° = 1.5)
YAW_CONT = 0.04  # cost per degree of orientation change from the previous frame (avoids jitter)
# Shoulder width gives |yaw| but not its sign; the sign comes from the nose, which fails if the head faces
# one way and the chest turns the other (e.g. winding up a punch). The mirrored chest is tried too.
MIRROR_COST = 2.0
YAW_SEARCH_PELVIS = (0, -10, 10, -20, 20, -40, 40)  # the hips (least reliable keypoints) are searched too
PELVIS_YAW_COST = 0.025  # cost per degree of moving the pelvis from its estimate (half the chest's: less reliable)
SPINE_TWIST = 45  # max turn of the chest relative to the pelvis (axial rotation of the spine)
SPINE_TWIST_COST = 0.04  # cost per degree of chest-pelvis twist: the hips follow the torso unless something prevents it
HEAD_TURN = 70  # max degrees the head turns relative to the chest (the head follows the nose)
ARM_BEND_MIN = 30  # below this flexion the sprite's elbow plane isn't reliable: the hand decides
# Forearm: angle of the back of the hand relative to the elbow tip, looking along the forearm and
# measured outward. Max supination ≈ aligned, neutral (thumb up) ≈ 85, max pronation ≈ 170;
# the inner arc is impossible. It is clamped and reported.
FOREARM = {"sup": -5, "neutral": 85, "pro": 170}
HINGE_CONT = 0.03  # cost per degree the elbow/knee plane turns from the previous frame (180° = 5.4)
FOREARM_SPEED = 45  # max degrees of pronation/supination per frame (60 fps: 2700°/s; a fast real one ~1500°/s)
JOINT_TOL, JOINT_COST = 30, 0.1  # elbow/knee with a given direction: tolerance (degrees) and cost per extra degree
FOOT_TURN = 35  # the foot points where the kneecap points ± this (tibia + ankle rotation)
WRIST = {"flex": 75, "ext": 70, "dev": 30}  # wrist: flexion (toward the palm), extension, lateral deviation


def rom_curve(table, phi):
    for (p0, t0), (p1, t1) in zip(table, table[1:]):
        if p0 <= phi <= p1:
            return t0 + (t1 - t0) * (phi - p0) / (p1 - p0)
    return table[-1][1]


def bend_twist(M_parent, u0, n0, u, v):
    """Rotation (degrees) the upper bone would need about its axis for the elbow / knee to
    bend in the plane of (u, v). Near ±180 = bending backwards. 0 if the limb is nearly straight."""
    un = u.normalized()
    n = u.cross(v)
    if n.length / max(u.length * v.length, 1e-9) < math.sin(math.radians(8)):
        return 0.0
    n_nt = (M_parent @ u0).rotation_difference(un) @ (M_parent @ n0)  # hinge without rotation
    a = (n_nt - un * n_nt.dot(un)).normalized()
    b = (n - un * n.dot(un)).normalized()
    return math.degrees(math.atan2(un.dot(a.cross(b)), a.dot(b)))


def rom_violation(limb, u, v, up, out, fwd, M_parent, u0, n0):
    """Degrees outside the human range: {"root": shoulder|hip, "mid": elbow|knee}.
    u, v: upper and lower segments; up: torso axis; out: outward on that side;
    fwd: torso forward; M_parent, u0, n0: parent pose and rest direction/hinge."""
    un, vn = u.normalized(), v.normalized()
    theta = math.degrees(math.acos(max(-1.0, min(1.0, -un.dot(up)))))
    h = un - up * un.dot(up)
    phi = math.degrees(math.atan2(h.dot(fwd), h.dot(out))) if h.length > 1e-6 else 0.0
    table = ROM_SHOULDER if limb == "arm" else ROM_HIP
    flex = math.degrees(un.angle(vn))
    twist = abs(bend_twist(M_parent, u0, n0, u, v))
    return {"root": max(0.0, theta - rom_curve(table, phi)),
            "mid": max(0.0, flex - FLEX_MAX) + max(0.0, twist - TWIST_LIMIT[limb])}


def limited_hinge(M_parent, u0, n0, u, n_req, limit, signed=False, share=1.0):
    """Hinge axis (elbow/knee) for the upper bone pointing at `u`.
    Starts from the minimal rotation from the parent's pose (no twist) and adds the twist the
    data's bend plane asks for (`n_req`), limited to ±limit degrees. If the data asks to bend
    backwards, not twisting is preferred (avoids twisted skin). signed: n_req is a directed axis (not
    flipped); share: fraction of the requested twist this bone takes."""
    u = u.normalized()
    d_pp, n_pp = M_parent @ u0, M_parent @ n0
    n_nt = d_pp.rotation_difference(u) @ n_pp  # hinge without twist
    if n_req is None:
        return n_nt
    a = (n_nt - u * n_nt.dot(u)).normalized()
    b = (n_req - u * n_req.dot(u)).normalized()
    if a.dot(b) < 0 and not signed:
        b = -b
    tau = math.atan2(u.dot(a.cross(b)), a.dot(b)) * share
    lim = math.radians(limit)
    return Quaternion(u, max(-lim, min(lim, tau))) @ n_nt


def protraction(u, v, fwd, side, elev=0.0):
    """Clavicle rotation. Protraction (about the vertical axis): the scapula wraps around the ribs and brings
    the shoulder forward according to how much the whole arm (upper arm + forearm) goes forward or across the
    body (toward the midline), up to PROTRACTION. Elevation `elev` (degrees, + raises the shoulder; see
    clavicle_elevation). side = +1 for R, -1 for L."""
    E = Matrix.Rotation(math.radians(-elev * side), 3, fwd) if elev else Matrix.Identity(3)
    w = u.normalized() + v.normalized()
    w.z = 0
    if w.length < 1e-6:
        return E
    w.normalize()
    medial = fwd.cross(UP) * -side  # chest's right = fwd × UP
    deg = PROTRACTION * min(1.0, max(0.0, w.dot(fwd)) + max(0.0, w.dot(medial)))
    return E @ Matrix.Rotation(math.radians(deg) * side, 3, UP)


def clavicle_elevation(dz, sho_w):
    """Elevation (degrees) of the R and L clavicles so the R shoulder ends up `dz` meters higher than the L
    (on top of what the chest already gives): half each, shifting to the other whatever exceeds CLAV_ELEV."""
    lo, hi = CLAV_ELEV
    d = 2 * math.degrees(math.asin(max(-1.0, min(1.0, dz / sho_w))))  # R elevation minus L elevation
    er, el = d / 2, -d / 2
    if er < lo:
        er, el = lo, lo - d
    elif el < lo:
        el, er = lo, lo + d
    return max(lo, min(hi, er)), max(lo, min(hi, el))


def hand_goal(hand, straight, f_ch):
    """(direction, palm) requested for the hand. hand = (mode, 2D keypoint direction, dorsum | None);
    straight: direction of the straight hand (follows the forearm). palm None = the hand isn't rotated."""
    mode, hdir, dors = hand
    # the direction of the hand keypoints isn't reliable (6-15 px hands in sprites, sometimes moved
    # by fix_pose: the fingers "rotate" from one frame to the next); only push bends the wrist, and from the
    # keypoints it only takes whether the fingers point up or down
    if mode != "push" or hdir.length < 1e-6:
        hdir = straight
    elif mode == "push":  # bent wrist: fingers up/down according to the keypoints, palm forward
        hdir = UP * (1 if hdir.z >= 0 else -1) + f_ch * 0.35
    hdir = hdir.normalized()
    palm = -dors if dors is not None else (None if mode == "fist" else f_ch)
    if palm is not None and hdir.cross(palm).length < 1e-3:
        palm = None
    return hdir, palm


def joint_tip(u, v):
    """Where the elbow tip / kneecap points: upper segment minus lower."""
    return (u.normalized() - v.normalized()).normalized()


def forearm_frame(s, v, n_arm):
    """(elbow tip, outward): axes ⊥ to the forearm v. n_arm: elbow hinge (direction of u×v at rest)."""
    n = (n_arm - v * n_arm.dot(v)).normalized()
    return v.cross(n).normalized(), (n if s == "r" else -n)


def dorsum_angle(s, v, n_arm, dors):
    """Angle (degrees) of the dorsum relative to the elbow tip, looking along the forearm, + outward."""
    tip, out = forearm_frame(s, v.normalized(), n_arm)
    return math.degrees(math.atan2(dors.dot(out), dors.dot(tip)))


def forearm_excess(a):
    """Degrees outside FOREARM (distance to the nearest limit; the inner arc is impossible)."""
    lo, hi = FOREARM["sup"], FOREARM["pro"]
    return 0.0 if lo <= a <= hi else min((lo - a) % 360, (a - hi) % 360)


def straight_dorsum(v, hdir, palm):
    """Requested dorsum with the wrist straightened (undoes the hand's deviation from the forearm)."""
    return -(v.normalized().rotation_difference(hdir).inverted() @ palm)

# Finger pose (degrees per phalanx: metacarpal, 01, 02, 03 / thumb 01, 02, 03)
HAND_PRESETS = {
    "fist": {"finger": (0, 85, 95, 60), "thumb": (15, 35, 35)},
    "cup":  {"finger": (0, 25, 25, 15), "thumb": (5, 10, 10)},
    "open": {"finger": (0, 0, 0, 0),    "thumb": (0, 0, 0)},
    "push": {"finger": (0, -5, -5, 0),  "thumb": (0, 0, 0)},
}
FINGERS = ("index", "middle", "ring", "pinky")

# Default mapping: Unreal mannequin (Quinn / Manny)
DEFAULT_BONES = {
    "pelvis": "pelvis", "spine": [f"spine_0{i}" for i in range(1, 6)], "neck": ["neck_01", "neck_02"],
    "head": "head",
    **{f"{b}_{s}": f"{b}_{s}" for b in ("upperarm", "lowerarm", "hand", "thigh", "calf", "foot", "ball")
       for s in "rl"},
    # forearm twist bones, from elbow to wrist (they share the pronation); [] if the model has none
    **{f"forearm_twist_{s}": [f"lowerarm_twist_02_{s}", f"lowerarm_twist_01_{s}"] for s in "rl"},
    **{f"fingers_{s}": {**{f: [f"{f}_metacarpal_{s}", f"{f}_01_{s}", f"{f}_02_{s}", f"{f}_03_{s}"]
                           for f in FINGERS},
                        "thumb": [f"thumb_0{i}_{s}" for i in (1, 2, 3)]} for s in "rl"},
}


# ---------- utilities ----------
def frames_of(key, n):
    a, _, b = str(key).partition("-")
    return range(int(a), int(b or a) + 1) if 1 <= int(a) <= n else range(0)


def per_frame(d, n):
    out = {}
    for k, v in (d or {}).items():
        for f in frames_of(k, n):
            out[f] = v
    return out


def frame3(x_axis, y_axis):
    """Rotation matrix with Y = y_axis and X = x_axis orthogonalized."""
    y = y_axis.normalized()
    x = (x_axis - y * x_axis.dot(y)).normalized()
    return Matrix((x, y, x.cross(y))).transposed()


def lift(v2, length, k, sign):
    """2D vector in px (y down) -> 3D (X right, Y depth, Z up)."""
    x, z = v2[0] * k, -v2[1] * k
    d2 = length * length - (x * x + z * z)
    return Vector((x, sign * math.sqrt(d2) if d2 > 0 else 0.0, z))


def yaw_to_right(deg):
    t = math.radians(deg)
    return Vector((-math.cos(t), math.sin(t), 0))


def right_to_yaw(r):
    return math.degrees(math.atan2(r.y, -r.x))


def spine_dir(v2, length, k, fwd, right):
    """Spine direction: d = a·UP + b·fwd + c·right that projects to v2 (px, y down).
    Among the exact-length solutions and the one without sideways lean (c = 0), it picks one penalizing
    sideways lean heavily and backward lean somewhat: a hunched sprite (short torso) is not
    a spine leaning to one side."""
    x2, a = v2[0] * k, -v2[1] * k
    r2 = max(0.0, length * length - a * a)
    fx, rx = fwd.x, right.x  # fwd and right horizontal and orthonormal => fx² + rx² = 1
    cands = []
    if r2 >= x2 * x2:
        h = math.sqrt(r2 - x2 * x2)
        cands += [(x2 * fx - h * rx, x2 * rx + h * fx), (x2 * fx + h * rx, x2 * rx - h * fx)]
    else:
        cands.append((x2 * fx, x2 * rx))
    if abs(fx) > 0.2:
        cands.append((x2 / fx, 0.0))
    score = lambda bc: (4 * bc[1] ** 2 + (math.hypot(*bc) - math.sqrt(r2)) ** 2
                        + (2 * bc[0] ** 2 if bc[0] < 0 else 0))
    b, c = min(cands, key=score)
    return (UP * a + fwd * b + right * c).normalized()


def seg_point_dist(p, a, b):
    ab = b - a
    t = max(0.0, min(1.0, (p - a).dot(ab) / max(ab.length_squared, 1e-12)))
    return (p - (a + ab * t)).length


def seg_seg_dist(a, b, c, d, samples=9):
    """Approximate minimum distance between two segments (sampling)."""
    pts_ab = [a.lerp(b, i / (samples - 1)) for i in range(samples)]
    pts_cd = [c.lerp(d, i / (samples - 1)) for i in range(samples)]
    return min(min(seg_point_dist(p, c, d) for p in pts_ab), min(seg_point_dist(p, a, b) for p in pts_cd))


def torso_penetration(caps, up, right, height, rad):
    """Penetration (m) of capsules into the torso, modeled as an elliptic cylinder (width != depth)
    from the hip center (origin) up to the neck."""
    fwd = up.cross(right)
    worst = 0.0
    for a, b, rl in caps:
        for i in range(9):
            p = a.lerp(b, i / 8)
            if not -0.05 < p.dot(up) < height + 0.05:
                continue
            ea, eb = rad["torso_side"] + rl, rad["torso_front"] + rl
            q = (p.dot(right) / ea) ** 2 + (p.dot(fwd) / eb) ** 2
            if q < 1:
                worst = max(worst, (1 - math.sqrt(q)) * min(ea, eb))
    return worst


# ---------- rig ----------
class Rig:
    """Skeleton at rest (orientations, joints) + body measurements (profile)."""

    def __init__(self, arm, bones, measures=None):
        self.arm, self.B = arm, bones
        mw = arm.matrix_world
        self.to_arm = mw.inverted().to_3x3()
        b = arm.data.bones
        self.rest = {x.name: x.matrix_local.to_3x3().normalized() for x in b}  # orientation (= world)
        self.head = {x.name: mw @ x.head_local for x in b}                      # world position
        self.order = []
        stack = [x for x in b if x.parent is None]
        while stack:
            x = stack.pop(0)
            self.order.append(x.name)
            stack = list(x.children) + stack
        self.parent = {x.name: x.parent.name if x.parent else None for x in b}
        h, B = self.head, bones
        self.J = {}
        for s in "rl":
            for j, bone in (("sho", "upperarm"), ("elb", "lowerarm"), ("wri", "hand"), ("hip", "thigh"),
                            ("kne", "calf"), ("ank", "foot"), ("ball", "ball")):
                self.J[f"{j}_{s}"] = h[B[f"{bone}_{s}"]]
        J = self.J
        self.neck = (J["sho_r"] + J["sho_l"]) / 2
        self.hipmid = (J["hip_r"] + J["hip_l"]) / 2
        up0 = self.neck - self.hipmid
        self.F_chest0 = frame3(J["sho_r"] - J["sho_l"], up0)
        self.F_pelvis0 = frame3(J["hip_r"] - J["hip_l"], up0)
        self.limb0 = {}
        for s in "rl":
            u, v = J[f"elb_{s}"] - J[f"sho_{s}"], J[f"wri_{s}"] - J[f"elb_{s}"]
            self.limb0[f"arm_{s}"] = (frame3(u.cross(v), u), frame3(u.cross(v), v))
            u, v = J[f"kne_{s}"] - J[f"hip_{s}"], J[f"ank_{s}"] - J[f"kne_{s}"]
            n = J["hip_l"] - J["hip_r"]  # knee hinge at rest: lateral axis (toward the left)
            fd = J[f"ball_{s}"] - J[f"ank_{s}"]
            self.limb0[f"leg_{s}"] = (frame3(n, u), frame3(n, v), frame3(n, fd))
            mid = B[f"fingers_{s}"]["middle"]
            d = h[mid[1]] - h[B[f"hand_{s}"]]
            c = h[mid[-1]] - h[mid[1]]
            palm = (c - d.normalized() * c.dot(d.normalized())).normalized()  # side the fingers close toward
            self.limb0[f"hand_{s}"] = (d, palm)
        if measures is None:
            measures = self.measure()
        self.measures = measures
        self.L, self.radius, self.hand_len = measures["lengths"], measures["radii"], measures["hand_len"]

    # --- measurements (saved in the profile) ---
    def measure(self):
        J, h, B = self.J, self.head, self.B
        L = {"spine": (self.neck - self.hipmid).length,
             "sho_w": (J["sho_r"] - J["sho_l"]).length, "hip_w": (J["hip_r"] - J["hip_l"]).length,
             "uarm": (J["elb_r"] - J["sho_r"]).length, "farm": (J["wri_r"] - J["elb_r"]).length,
             "thigh": (J["kne_r"] - J["hip_r"]).length, "calf": (J["ank_r"] - J["kne_r"]).length,
             "foot": (J["ball_r"] - J["ank_r"]).length * 1.35}  # ankle -> tip of the foot
        hand_len = (h[B["fingers_r"]["middle"][1]] - h[B["hand_r"]]).length
        return {"lengths": L, "hand_len": hand_len, "radii": self.body_radii()}

    def part_bones(self, root, stop=()):
        """The bone and its descendants, without entering the `stop` bones (another body part)."""
        out, stack = set(), [self.arm.data.bones[root]]
        while stack:
            x = stack.pop()
            out.add(x.name)
            stack += [c for c in x.children if c.name not in stop]
        return out

    def body_radii(self):
        """Radius of each part (capsule) on the rest mesh: 75th percentile of the distance from its
        vertices to the bone segment (R side). Torso: half width and half depth separately."""
        J, h, B = self.J, self.head, self.B
        stops = {B[k] for k in B if isinstance(B[k], str)} | set(B["spine"]) | set(B["neck"])
        parts = {
            "torso": (self.hipmid, self.neck, {B["pelvis"], *B["spine"]}),
            "head":  (h[B["head"]], h[B["head"]] + Vector((0, 0, 0.12)), {B["head"]}),
            "uarm":  (J["sho_r"], J["elb_r"], self.part_bones(B["upperarm_r"], stops)),
            "farm":  (J["elb_r"], J["wri_r"], self.part_bones(B["lowerarm_r"], stops)),
            "hand":  (J["wri_r"], h[B["fingers_r"]["middle"][1]], self.part_bones(B["hand_r"])),
            "thigh": (J["hip_r"], J["kne_r"], self.part_bones(B["thigh_r"], stops)),
            "calf":  (J["kne_r"], J["ank_r"], self.part_bones(B["calf_r"], stops)),
        }
        owner = {bone: k for k, (_, _, bones) in parts.items() for bone in bones}
        mesh = next(c for c in self.arm.children if c.type == "MESH")
        names = {g.index: g.name for g in mesh.vertex_groups}
        dist = {k: [] for k in parts}
        side, front = [], []
        ab = self.neck - self.hipmid
        mw = mesh.matrix_world
        for v in mesh.data.vertices:
            if not v.groups:
                continue
            k = owner.get(names[max(v.groups, key=lambda x: x.weight).group])
            if not k:
                continue
            p = mw @ v.co
            a, b, _ = parts[k]
            dist[k].append(seg_point_dist(p, a, b))
            if k == "torso":
                t = max(0.0, min(1.0, (p - self.hipmid).dot(ab) / ab.length_squared))
                d = p - (self.hipmid + ab * t)
                side.append(abs(d.dot(self.F_chest0.col[0])))   # lateral axis at rest
                front.append(abs(d.dot(self.F_chest0.col[2])))  # front-back axis at rest
        p75 = lambda d: sorted(d)[int(len(d) * 0.75)] if d else 0.05
        out = {k: p75(d) for k, d in dist.items()}
        out["torso_side"], out["torso_front"] = p75(side), p75(front)
        return out

    def signature(self):
        mesh = next((c for c in self.arm.children if c.type == "MESH"), None)
        data = {"bones": len(self.arm.data.bones), "verts": len(mesh.data.vertices) if mesh else 0,
                "joints": {k: [round(x, 3) for x in v] for k, v in sorted(self.J.items())}}
        return hashlib.md5(json.dumps(data, sort_keys=True).encode()).hexdigest()

    def curl_axes(self, s):
        """Local axis of each phalanx for closing toward the palm."""
        h, rest = self.head, self.rest
        palm = self.limb0[f"hand_{s}"][1]
        axes = {}
        fingers = self.B[f"fingers_{s}"]
        for chain in [fingers[f] for f in FINGERS] + [fingers["thumb"]]:
            for i, b in enumerate(chain):
                d = (h[chain[i + 1]] - h[b]) if i + 1 < len(chain) else (h[b] - h[chain[i - 1]])
                k = d.normalized().cross(palm)
                if k.length > 1e-6:
                    axes[b] = (rest[b].transposed() @ k).normalized()
        return axes


def load_rig(arm):
    """Reads the rig profile; if it's missing or the model changed, measures again and rewrites it."""
    path = cfg_path("RIG_PROFILE")
    prof = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    bones = {**DEFAULT_BONES, **prof.get("bones", {})}  # new roles in the script take the default
    new_keys = bones != prof.get("bones")
    prof["bones"] = bones
    rig = Rig(arm, bones, prof.get("measures"))  # with no saved measurements, it measures here
    sig = rig.signature()
    remeasured = prof.get("signature") != sig or "measures" not in prof
    if remeasured and "measures" in prof:  # the model changed: measure again
        rig = Rig(arm, bones)
    if remeasured or new_keys:
        prof.update({"armature": arm.name, "signature": sig, "measures": rig.measures})
        path.write_text(json.dumps(prof, indent=2), encoding="utf-8")
    return rig, remeasured


# ---------- 2D -> 3D per frame ----------
def solve_frames(frames, rig, corr):
    n = len(frames)
    P = [[Vector(p["people"][0]["pose_keypoints_2d"][i * 3:i * 3 + 2]) for i in range(18)] for p in frames]
    FT = [[Vector(p["people"][0]["foot_keypoints_2d"][i * 3:i * 3 + 2]) for i in range(6)] for p in frames]
    HD = [{s: [Vector(p["people"][0][f"hand_{side}_keypoints_2d"][i * 3:i * 3 + 2]) for i in range(21)]
           for s, side in (("r", "right"), ("l", "left"))} for p in frames]
    # back-of-hand normal (fix_pose copies it from corrections.json): camera (x right, y up, z to camera) -> world
    to_world = lambda d: Vector((d[0], -d[2], d[1])).normalized() if d else None
    DS = [{s: to_world(p["people"][0].get(f"hand_{side}_dorsum")) for s, side in (("r", "right"), ("l", "left"))}
          for p in frames]
    # elbow tip / kneecap (same format): {"arm_r": vec | None, "leg_l": ...}
    JD = [{f"{limb}_{s}": to_world(p["people"][0].get(f"{part}_{side}_dir"))
           for limb, part in (("arm", "elbow"), ("leg", "knee")) for s, side in (("r", "right"), ("l", "left"))}
          for p in frames]
    L, rad = rig.L, rig.radius

    def max_len(pairs):
        """Real length of the bone in px = the longest seen, not counting those over 1.3 × p75 (misplaced
        points: foreshortening only shortens; it's the same warning as fix_pose)."""
        ls = sorted((P[f][a] - P[f][b]).length for f in range(n) for a, b in pairs)
        p75 = ls[int(len(ls) * 0.75)]
        return max(x for x in ls if x <= 1.3 * p75) or 1.0

    k = {"uarm": L["uarm"] / max_len([(RSHO, RELB), (LSHO, LELB)]),
         "farm": L["farm"] / max_len([(RELB, RWRI), (LELB, LWRI)]),
         "thigh": L["thigh"] / max_len([(RHIP, RKNE), (LHIP, LKNE)]),
         "calf": L["calf"] / max_len([(RKNE, RANK), (LKNE, LANK)])}
    k["spine"] = L["spine"] / max((P[f][NECK] - (P[f][RHIP] + P[f][LHIP]) / 2).length for f in range(n))
    k["g"] = (k["thigh"] + k["calf"]) / 2  # global px -> m (translation, feet)

    pc = corr.get("pose3d", {})
    # the character's front-view widths, as a fraction of the leg length (thigh + shin) in px;
    # without this the model's scale is used and a wider character would always look front-on
    leg_px = L["thigh"] / k["thigh"] + L["calf"] / k["calf"]
    widths = pc.get("widths", {})
    k["sho_w"] = L["sho_w"] / (widths["shoulder"] * leg_px) if "shoulder" in widths else k["g"]
    k["hip_w"] = L["hip_w"] / (widths["hip"] * leg_px) if "hip" in widths else k["g"]

    fcorr = per_frame(pc.get("frames"), n)
    hands = per_frame(pc.get("hands"), n)
    facing = pc.get("facing", "left")
    out, prev = [], {}
    for f in range(n):
        p, c = P[f], fcorr.get(f + 1, {})
        if p[NOSE].x < p[NECK].x - 3:
            facing = "left"
        elif p[NOSE].x > p[NECK].x + 3:
            facing = "right"
        facing = c.get("facing", facing)
        sg = 1 if facing == "left" else -1  # facing left, the R side is far from the camera (Y>0)

        def torso_right(a, b, wkey, key):
            if key in c:
                return yaw_to_right(c[key])
            return lift(p[a] - p[b], L[wkey], k[wkey], sg).normalized()

        r_est = torso_right(RSHO, LSHO, "sho_w", "yaw_chest")
        r_pv = torso_right(RHIP, LHIP, "hip_w", "yaw_pelvis")
        hipmid = (p[RHIP] + p[LHIP]) / 2
        depth = c.get("depth", {})
        arm_px = L["uarm"] / k["uarm"] + L["farm"] / k["farm"]
        hands_close = (p[RWRI] - p[LWRI]).length < 0.25 * arm_px
        # the chest orientation is the most uncertain: variants are tried and the lowest total cost wins
        hand_in = {}
        for s in "rl":
            mode = hands.get(f + 1, "fist")
            mode = mode.get(s, "fist") if isinstance(mode, dict) else mode
            hk = HD[f][s]
            hand_in[s] = (mode, Vector(((hk[9] - hk[0]).x, 0, -(hk[9] - hk[0]).y)), DS[f][s])
        fixed = "yaw_chest" in c
        wrap = lambda a: (a + 180) % 360 - 180
        # the chest / pelvis can't invert the order of shoulders / hips seen in 2D
        # (nearly overlapping = profile: any order)
        sho_dx, hip_dx = p[RSHO].x - p[LSHO].x, p[RHIP].x - p[LHIP].x
        sho_dx, hip_dx = (d if abs(d) > 3 else 0.0 for d in (sho_dx, hip_dx))
        rot = lambda deg, r: Matrix.Rotation(math.radians(deg), 3, UP) @ r
        pelvis = [(po, rot(po, r_pv)) for po in ((0,) if "yaw_pelvis" in c else YAW_SEARCH_PELVIS)]
        pelvis = [(po, r) for po, r in pelvis if r.x * hip_dx >= 0]
        best_pose = None
        for mirror in (False,) if fixed else (False, True):
            base = Vector((r_est.x, -r_est.y, r_est.z)) if mirror else r_est  # same width, the other side forward
            for off in (0,) if fixed else YAW_SEARCH:
                r_ch = rot(off, base)
                if r_ch.x * sho_dx < 0:
                    continue
                for poff, r_p in pelvis:
                    twist = abs(wrap(right_to_yaw(r_ch) - right_to_yaw(r_p)))
                    total, res, prev_new = pose_for(r_ch, r_p, hipmid, p, depth, hands_close, prev, rig, L, k,
                                                    rad, hand_in, JD[f])
                    total += (YAW_COST * abs(off) + PELVIS_YAW_COST * abs(poff) + MIRROR_COST * mirror
                              + SPINE_TWIST_COST * twist + ROM_COST * max(0.0, twist - SPINE_TWIST))
                    if "yaw" in prev:
                        total += YAW_CONT * (abs(wrap(res["yaw_chest"] - prev["yaw"]))
                                             + abs(wrap(res["yaw_pelvis"] - prev["yaw_p"])))
                    if best_pose is None or total < best_pose[0]:
                        best_pose = (total, res, prev_new)
                        res["chest_mirror"] = mirror
                        if twist > SPINE_TWIST + 1:
                            res["rom"]["spine"] = round(twist - SPINE_TWIST)
        _, res, prev = best_pose
        prev["yaw"], prev["yaw_p"] = res["yaw_chest"], res["yaw_pelvis"]
        res["facing"] = facing
        # head: follows the nose (estimated orientation without mirror), limited relative to the chest
        turn = max(-HEAD_TURN, min(HEAD_TURN, (right_to_yaw(r_est) - res["yaw_chest"] + 180) % 360 - 180))
        up_ch = (res["Q_chest"] @ rig.F_chest0).col[1]
        res["Q_head"] = frame3(yaw_to_right(res["yaw_chest"] + turn), up_ch) @ rig.F_chest0.transposed()
        f_ch = res["f_ch"]
        for s in "rl":
            # foot: ankle -> tip (average of big toe / small toe). Points where the kneecap points
            # (± FOOT_TURN); if the knee is straight and there's no data, toward the chest's front.
            toe = (FT[f][3] + FT[f][4]) / 2 if s == "r" else (FT[f][0] + FT[f][1]) / 2
            ank = p[RANK] if s == "r" else p[LANK]
            feet = [lift(toe - ank, L["foot"], k["g"], sg2) for sg2 in (1, -1)]
            u, v, nrm = res["limbs"][f"leg_{s}"]
            J = JD[f][f"leg_{s}"]
            vn = v.normalized()
            n_k = nrm if nrm is not None else (J.cross(u.normalized()) if J is not None else None)
            if n_k is None or n_k.length < 1e-6:
                res["limbs"][f"foot_{s}"] = max(feet, key=lambda x: x.dot(f_ch))
            else:
                cap = vn.cross((n_k - vn * n_k.dot(vn)).normalized())  # kneecap, ⊥ to the shin
                turn = lambda x: math.degrees(cap.angle(x - vn * x.dot(vn), math.pi))
                foot = min(feet, key=turn)
                res["limbs"][f"foot_{s}"] = foot
                if turn(foot) > FOOT_TURN + 1:
                    res["rom"][f"foot_{s}"] = round(turn(foot) - FOOT_TURN)
            res["limbs"][f"hand_{s}"] = hand_in[s]  # (mode, 2D direction, dorsum)
        out.append(res)
    return out, k


def pose_for(r_ch, r_pv, hipmid, p, depth, hands_close, prev, rig, L, k, rad, hand_in, joint_in):
    """Solves arms and legs for a given chest orientation. hand_in: {"r"|"l": (mode, 2D dir, dorsum)};
    joint_in: {"arm_r"|...: requested elbow tip / kneecap | None}. The requested elbow/knee direction
    chooses the depth signs; the requested palm adds the impossible forearm twist to the ROM.
    Returns (total cost, frame result, updated continuity)."""
    prev = dict(prev)
    f_ch = UP.cross(r_ch); f_ch.z = 0; f_ch.normalize()
    r_h = r_ch.copy(); r_h.z = 0; r_h.normalize()
    up = spine_dir(p[NECK] - hipmid, L["spine"], k["spine"], f_ch, r_h)
    res = {"yaw_chest": round(right_to_yaw(r_ch)), "yaw_pelvis": round(right_to_yaw(r_pv)),
           "Q_chest": frame3(r_ch, up) @ rig.F_chest0.transposed(),
           "Q_pelvis": frame3(r_pv, up) @ rig.F_pelvis0.transposed(),
           "hipmid": hipmid, "f_ch": f_ch, "signs": {}, "limbs": {}, "collisions": {}, "rom": {},
           "joint_dir": joint_in}
    total = 0.0
    # clavicles: shoulder height difference the sprite shows and the chest doesn't explain
    # (the spine doesn't lean sideways): one shoulder drops when reaching forward, the other rises
    dz = (p[LSHO].y - p[RSHO].y) * k["g"] - frame3(r_ch, up).col[0].z * L["sho_w"]
    elev = dict(zip("rl", clavicle_elevation(dz, L["sho_w"])))
    res["clav_elev"] = {s: round(e) for s, e in elev.items()}
    # 3D skeleton with the model's proportions (origin = hip center) to measure collisions
    neck3 = up * L["spine"]
    r_t = (r_ch - up * r_ch.dot(up)).normalized()   # chest's right, perpendicular to the spine
    r_pt = (r_pv - up * r_pv.dot(up)).normalized()  # pelvis's right
    root3 = {"arm_r": neck3 + r_ch * L["sho_w"] / 2, "arm_l": neck3 - r_ch * L["sho_w"] / 2,
             "leg_r": r_pv * L["hip_w"] / 2, "leg_l": -r_pv * L["hip_w"] / 2}

    def capsules(limb, key, u, v):
        a = root3[key]
        if limb == "arm":  # the shoulder moves forward with the clavicle
            a = neck3 + protraction(u, v, f_ch, 1 if key.endswith("r") else -1, elev[key[-1]]) @ (a - neck3)
        b = a + u.normalized() * L["uarm" if limb == "arm" else "thigh"]
        e = b + v.normalized() * L["farm" if limb == "arm" else "calf"]
        if limb == "arm":
            return [(a.lerp(b, 0.4), b, rad["uarm"]), (b, e, rad["farm"]),
                    (e, e + v.normalized() * rig.hand_len, rad["hand"])]
        return [(a.lerp(b, 0.5), b, rad["thigh"]), (b, e, rad["calf"])]

    torso_mid = neck3 / 2  # torso center (origin = hips), for balance
    spec = {"arm": ({"r": (RSHO, RELB, RWRI), "l": (LSHO, LELB, LWRI)}, ("uarm", "farm"), r_ch, ("elbow", "wrist")),
            "leg": ({"r": (RHIP, RKNE, RANK), "l": (LHIP, LKNE, LANK)}, ("thigh", "calf"), r_pv, ("knee", "ankle"))}
    for limb, (joints, (lu, lv), side, (j1, j2)) in spec.items():
        # options for each side with their own cost
        opts = {}
        for s, (i0, i1, i2) in joints.items():
            key = f"{limb}_{s}"
            u2, v2 = p[i1] - p[i0], p[i2] - p[i1]
            opts[s] = []
            for s1 in ((depth[f"{j1}_{s}"],) if f"{j1}_{s}" in depth else (1, -1)):
                for s2 in ((depth[f"{j2}_{s}"],) if f"{j2}_{s}" in depth else (1, -1)):
                    u, v = lift(u2, L[lu], k[lu], s1), lift(v2, L[lv], k[lv], s2)
                    nrm = u.cross(v)
                    bend = nrm.length / max(u.length * v.length, 1e-9)
                    # human range of motion: shoulder/hip and elbow/knee (bending backwards included)
                    r_side = r_t if limb == "arm" else r_pt
                    F0u = rig.limb0[key][0]
                    M_par = (protraction(u, v, f_ch, 1 if s == "r" else -1, elev[s]) @ res["Q_chest"] if limb == "arm"
                             else res["Q_pelvis"])
                    rom = rom_violation(limb, u, v, up, r_side * (1 if s == "r" else -1), up.cross(r_side),
                                        M_par, F0u.col[1], F0u.col[0])
                    J = joint_in.get(key)
                    dir_err, fa = 0.0, None
                    if J is not None and bend >= math.sin(math.radians(8)):  # elbow/knee toward where requested
                        dir_err = max(0.0, math.degrees(joint_tip(u, v).angle(J)) - JOINT_TOL)
                    if limb == "arm":
                        hd, palm = hand_goal(hand_in[s], v.normalized(), f_ch)
                        n_el = None  # elbow hinge for this option: from the data if bent, otherwise from the given direction
                        if bend >= math.sin(math.radians(ARM_BEND_MIN)):
                            n_el = limited_hinge(M_par, F0u.col[1], F0u.col[0], u, nrm, TWIST_LIMIT["arm"])
                        elif J is not None:
                            n_el = J.cross(u.normalized())
                        # only with an explicit dorsum: a preset's palm (push) is approximate and adapts
                        if hand_in[s][2] is not None and palm is not None and n_el is not None and n_el.length > 1e-6:
                            # with this elbow, does the requested dorsum fall within the forearm's possible arc?
                            fa = dorsum_angle(s, v, n_el, straight_dorsum(v, hd, palm))
                            rom["hand"] = forearm_excess(fa)
                    cost = ROM_COST * sum(rom.values()) + JOINT_COST * dir_err
                    # thigh / upper arm move forward-backward (sagittal plane), not sideways
                    cost += 1.5 * abs(u.normalized().dot(side))
                    if key in prev:  # continuity with the previous frame: segment direction and bend plane
                        cost += (u.normalized() - prev[key][0]).length + (v.normalized() - prev[key][1]).length
                        if prev[key][2] is not None and bend >= math.sin(math.radians(8)):
                            cost += HINGE_CONT * math.degrees(nrm.normalized().angle(prev[key][2]))
                    caps = capsules(limb, key, u, v)
                    hits = {}
                    if limb == "arm":
                        pen = torso_penetration(caps[:2], up, r_t, L["spine"], rad)
                        if pen > 0.01:  # tolerance: brushing is fine
                            hits["torso"] = pen
                        # the hand may rest a little on the body if the hands are together
                        pen = torso_penetration(caps[2:], up, r_t, L["spine"], rad)
                        if pen > (0.04 if hands_close else 0.01):
                            hits["torso"] = max(hits.get("torso", 0.0), pen)
                    cost += 40 * sum(hits.values())  # 10 cm inside the body = 4
                    opts[s].append({"cost": cost, "signs": (s1, s2), "u": u, "v": v, "nrm": nrm, "bend": bend,
                                    "caps": caps, "hits": hits, "end": caps[1][1], "rom": rom,
                                    "dir_err": dir_err, "fa": fa, "tip": joint_tip(u, v) if bend > 0.05 else None})
        # evaluated options (for diagnosing from Blender; not in the REPORT)
        res.setdefault("options", {})[limb] = {s: [(o["signs"], round(o["cost"], 2), {x: round(y) for x, y in
                                                    o["rom"].items() if y}, {x: round(y * 100) for x, y in
                                                    o["hits"].items()}, round(o["dir_err"]),
                                                    o["fa"] and round(o["fa"]),
                                                    o["tip"] and [round(x, 2) for x in o["tip"]]) for o in opts[s]]
                                               for s in opts}
        # both limbs together: collision between them, balance and hands together
        best = None
        for a in opts["r"]:
            for b in opts["l"]:
                cost = a["cost"] + b["cost"]
                # hands together: hand-hand contact is intended, not a collision
                twin = max((ra + rb - seg_seg_dist(p1, p2, q1, q2)
                            for i, (p1, p2, ra) in enumerate(a["caps"])
                            for j, (q1, q2, rb) in enumerate(b["caps"])
                            if not (limb == "arm" and hands_close and i == j == 2)), default=0.0)
                # with the hands together the forearms go side by side: brushing is tolerated
                twin = twin if twin > (0.03 if limb == "arm" and hands_close else 0.01) else 0.0
                cost += 40 * twin
                if limb == "leg":  # balance: the midpoint of the feet, under the torso (in depth)
                    cost += 10 * abs((a["end"].y + b["end"].y) / 2 - torso_mid.y)
                elif hands_close:  # hands together in 2D => together in 3D
                    cost += 25 * abs(a["end"].y - b["end"].y)
                if best is None or cost < best[0]:
                    best = (cost, a, b, twin)
        cost, a, b, twin = best
        total += cost
        if twin:
            res["collisions"][f"{limb}_l~{limb}_r"] = round(twin * 100)
        for s, o in (("r", a), ("l", b)):
            key = f"{limb}_{s}"
            for name, m in o["hits"].items():
                res["collisions"][f"{key}~{name}"] = round(m * 100)
            names = {"arm": ("shoulder", "elbow"), "leg": ("hip", "knee")}[limb]
            for part, joint in zip(("root", "mid"), names):
                if o["rom"][part] > 1:
                    res["rom"][f"{joint}_{s}"] = round(o["rom"][part])
            if o["dir_err"] > 1:  # the elbow/knee can't point as requested (beyond JOINT_TOL)
                res["rom"][f"{names[1]}_dir_{s}"] = round(o["dir_err"])
            # nearly straight: the bend plane isn't reliable -> no twist (limited_hinge decides)
            min_bend = ARM_BEND_MIN if limb == "arm" else 8
            nrm = o["nrm"].normalized() if o["bend"] >= math.sin(math.radians(min_bend)) else None
            prev[key] = (o["u"].normalized(), o["v"].normalized(),
                         o["nrm"].normalized() if o["bend"] >= math.sin(math.radians(8)) else None)
            res["signs"][key] = o["signs"]
            res["limbs"][key] = (o["u"], o["v"], nrm)
    return total, res, prev


# ---------- apply to the rig ----------
def desired_rotations(rig, res):
    B, R = rig.B, {}
    Qp, Qc = res["Q_pelvis"], res["Q_chest"]
    R[B["pelvis"]] = Qp @ rig.rest[B["pelvis"]]
    for i, b in enumerate(B["spine"], 1):
        R[b] = Qp.to_quaternion().slerp(Qc.to_quaternion(), i / len(B["spine"])).to_matrix() @ rig.rest[b]
    qc, qh = Qc.to_quaternion(), res.get("Q_head", Qc).to_quaternion()
    chain = [*B["neck"], B["head"]]
    for i, b in enumerate(chain, 1):  # the head's turn relative to the chest is spread over the neck
        R[b] = qc.slerp(qh, i / len(chain)).to_matrix() @ rig.rest[b]
    for s in "rl":
        u, v, nrm = res["limbs"][f"arm_{s}"]
        F0u, F0v = rig.limb0[f"arm_{s}"]
        clav = rig.parent[B[f"upperarm_{s}"]]
        f_ch = res["f_ch"]
        R[clav] = protraction(u, v, f_ch, 1 if s == "r" else -1, res["clav_elev"][s]) @ Qc @ rig.rest[clav]
        M = R[clav] @ rig.rest[clav].transposed()
        vn = v.normalized()
        hd, palm = hand_goal(res["limbs"][f"hand_{s}"], vn, f_ch)
        J = res.get("joint_dir", {}).get(f"arm_{s}")
        if nrm is None and J is not None:
            # nearly straight arm with data: the elbow points where requested (hinge = tip × arm)
            nrm = limited_hinge(M, F0u.col[1], F0u.col[0], u, J.cross(u.normalized()), TWIST_LIMIT["arm"],
                                signed=True)
        elif nrm is None and palm is not None:
            # nearly straight arm: the elbow plane doesn't come from the data; the humerus turns toward the
            # requested palm (hinge that leaves it neutral), sharing it with the forearm
            P = vn.rotation_difference(hd).inverted() @ palm
            P -= vn * P.dot(vn)
            nrm = limited_hinge(M, F0u.col[1], F0u.col[0], u, -P if s == "r" else P, TWIST_LIMIT["arm"],
                                signed=True, share=0.5)
        else:
            nrm = limited_hinge(M, F0u.col[1], F0u.col[0], u, nrm, TWIST_LIMIT["arm"])
        for bone, d, F0 in ((B[f"upperarm_{s}"], u, F0u), (B[f"lowerarm_{s}"], v, F0v)):
            R[bone] = frame3(nrm, d) @ F0.transposed() @ rig.rest[bone]
        hand_rotation(rig, R, res, s, nrm)
        u, v, nrm = res["limbs"][f"leg_{s}"]
        F0u, F0v, F0f = rig.limb0[f"leg_{s}"]
        par = rig.parent[B[f"thigh_{s}"]]
        M = R[par] @ rig.rest[par].transposed() if par in R else Qp
        J = res.get("joint_dir", {}).get(f"leg_{s}")
        if nrm is None and J is not None:  # nearly straight leg with data: the kneecap points where requested
            nrm = limited_hinge(M, F0u.col[1], F0u.col[0], u, J.cross(u.normalized()), TWIST_LIMIT["leg"],
                                signed=True)
        else:
            nrm = limited_hinge(M, F0u.col[1], F0u.col[0], u, nrm, TWIST_LIMIT["leg"])
        for bone, d, F0 in ((B[f"thigh_{s}"], u, F0u), (B[f"calf_{s}"], v, F0v),
                            (B[f"foot_{s}"], res["limbs"][f"foot_{s}"], F0f)):
            R[bone] = frame3(nrm, d) @ F0.transposed() @ rig.rest[bone]
    return R


def hand_rotation(rig, R, res, s, n_arm):
    """Hand = direction (the forearm's; push: up/down + forward)
    + palm (= -dorsum if there's data; otherwise toward the torso's front, or unchanged for a fist).
    The rotation relative to the straight hand is split into twist about the forearm (pronation /
    supination: the dorsum relative to the elbow tip is clamped to FOREARM and spread over the twist
    bones) and wrist deviation (reported if it leaves WRIST). n_arm: elbow hinge axis."""
    B = rig.B
    hand, low = B[f"hand_{s}"], B[f"lowerarm_{s}"]
    M_low = R[low] @ rig.rest[low].transposed()  # forearm rotation relative to rest
    Rs = M_low @ rig.rest[hand]                   # straight hand: same relation to the forearm as at rest
    d0, palm0 = rig.limb0[f"hand_{s}"]
    hdir, palm = hand_goal(res["limbs"][f"hand_{s}"], M_low @ d0, res["f_ch"])
    if palm is None:
        Rt = Rs
    else:
        Rt = frame3(hdir.cross(palm), hdir) @ frame3(d0.cross(palm0), d0).transposed() @ rig.rest[hand]

    v = res["limbs"][f"arm_{s}"][1].normalized()
    perp = lambda x: x - v * x.dot(v)
    T = (Rt @ Rs.transposed()).to_quaternion()
    xyz = lambda q: Vector((q.x, q.y, q.z))
    tw = Quaternion((T.w, *(v * v.dot(xyz(T)))))
    tw = tw.normalized() if tw.magnitude > 1e-9 else Quaternion()
    sw = T @ tw.inverted()
    # forearm: angle of the dorsum relative to the elbow tip (FOREARM: -5 supination .. 85 neutral .. 170)
    tip, out = forearm_frame(s, v, n_arm)
    p_s = M_low @ palm0  # palm of the straight hand
    ang = lambda p: math.degrees(math.atan2(-p.dot(out), -p.dot(tip)))  # dorsum = -palm
    a = ang(tw @ p_s)
    lo, hi = FOREARM["sup"], FOREARM["pro"]
    prev = res.get("prev_forearm", {}).get(s)  # angle reached on the previous frame
    target = a
    exc = forearm_excess(a)
    if exc > 0:
        res["rom"][f"forearm_{s}"] = round(exc)
        # to the limit nearest the previous frame (not the numerically nearest: it would jump from one limit to the other)
        target = (lo if abs(prev - lo) <= abs(prev - hi) else hi) if prev is not None else \
                 (lo if (lo - a) % 360 <= (a - hi) % 360 else hi)
    if prev is not None and abs(target - prev) > FOREARM_SPEED:  # max forearm speed
        res["rom"][f"forearm_lag_{s}"] = round(abs(target - prev) - FOREARM_SPEED)
        target = prev + math.copysign(FOREARM_SPEED, target - prev)
    if abs(target - a) > 0.5:
        t = math.radians(target)
        tw = perp(-(tw @ p_s)).rotation_difference(tip * math.cos(t) + out * math.sin(t)) @ tw
    res.setdefault("forearm_deg", {})[s] = round(ang(tw @ p_s), 1)
    # wrist: how much the hand deviates from the forearm axis, toward the palm / the back / the sides
    dd = sw @ v
    beta = math.degrees(v.angle(dd)) if (dd - v).length > 1e-6 else 0.0
    if beta > 1:
        e, p = perp(dd).normalized(), perp(tw @ p_s).normalized()
        flex, dev = beta * e.dot(p), beta * abs(e.dot(v.cross(p)))
        exc = max(0.0, flex - WRIST["flex"]) + max(0.0, -flex - WRIST["ext"]) + max(0.0, dev - WRIST["dev"])
        if exc > 1:
            res["rom"][f"wrist_{s}"] = round(exc)
    R[hand] = (sw @ tw).to_matrix() @ Rs
    # twist spread along the forearm (avoids the "candy wrapper" effect at the wrist)
    tau = 2 * math.atan2(xyz(tw).dot(v), tw.w)
    chain = [b for b in B.get(f"forearm_twist_{s}", []) if b in rig.rest]
    for i, b in enumerate(chain, 1):
        R[b] = Quaternion(v, tau * i / (len(chain) + 1)).to_matrix() @ M_low @ rig.rest[b]


def pose_frame(rig, res, curl, root_loc):
    """matrix_basis (quaternion) of each bone, in hierarchical order, + pelvis location."""
    R = desired_rotations(rig, res)
    pose, basis = {}, {}
    for b in rig.order:
        par, Rr = rig.parent[b], rig.rest[b]
        if b in R:
            Bq = Rr.transposed() @ (rig.rest[par] @ pose[par].transposed() if par else Matrix.Identity(3)) @ R[b]
            pose[b] = R[b]
        else:
            Bq = curl.get(b, Matrix.Identity(3))
            pose[b] = (pose[par] @ rig.rest[par].transposed() @ Rr if par else Rr) @ Bq
        basis[b] = Bq.to_quaternion()
    loc = rig.rest[rig.B["pelvis"]].transposed() @ (rig.to_arm @ root_loc)
    return basis, loc


def finger_curl(rig, res):
    out = {}
    for s in "rl":
        pre = HAND_PRESETS.get(res["limbs"][f"hand_{s}"][0], HAND_PRESETS["fist"])
        axes = rig.curl_axes(s)
        fingers = rig.B[f"fingers_{s}"]
        for chain, angles in [(fingers[f], pre["finger"]) for f in FINGERS] + [(fingers["thumb"], pre["thumb"])]:
            for b, deg in zip(chain, angles):
                if b in axes and deg:
                    out[b] = Quaternion(axes[b], math.radians(deg)).to_matrix()
    return out


def apply_basis(arm, rig, basis, loc):
    for name, q in basis.items():
        pb = arm.pose.bones[name]
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = q
    arm.pose.bones[rig.B["pelvis"]].location = loc


# ---------- verification ----------
def angle_errors(arm, rig, p2d):
    """Difference (degrees) between the 2D angle of each model bone (camera view) and the sprite's."""
    B, mw = rig.B, arm.matrix_world
    pos = {b.name: mw @ b.head for b in arm.pose.bones}
    err = {}
    for s, (sho, elb, wri, hip, kne, ank) in {"r": (RSHO, RELB, RWRI, RHIP, RKNE, RANK),
                                              "l": (LSHO, LELB, LWRI, LHIP, LKNE, LANK)}.items():
        for key, b0, b1, j0, j1 in ((f"uarm_{s}", "upperarm", "lowerarm", sho, elb),
                                    (f"farm_{s}", "lowerarm", "hand", elb, wri),
                                    (f"thigh_{s}", "thigh", "calf", hip, kne),
                                    (f"calf_{s}", "calf", "foot", kne, ank)):
            d3 = pos[B[f"{b1}_{s}"]] - pos[B[f"{b0}_{s}"]]
            d2 = p2d[j1] - p2d[j0]
            if d2.length > 3:  # in px; very short segments have no reliable angle
                e = math.degrees(math.atan2(d3.z, d3.x) - math.atan2(-d2.y, d2.x))
                err[key] = round(abs((e + 180) % 360 - 180))
    return err


# ---------- reference plane with the sprite ----------
def reference_plane(name, tmp, n, width, height, to_world):
    obj_name = f"Ref_{name}"
    img = bpy.data.images.load(str(tmp / "src_01.png"), check_existing=True)
    img.source = "SEQUENCE"
    mat = bpy.data.materials.get(obj_name) or bpy.data.materials.new(obj_name)
    nt = mat.node_tree
    nt.nodes.clear()
    tex = nt.nodes.new("ShaderNodeTexImage"); tex.image = img; tex.interpolation = "Closest"
    tex.image_user.frame_duration = n; tex.image_user.frame_start = 1
    tex.image_user.frame_offset = 0; tex.image_user.use_auto_refresh = True
    sep = nt.nodes.new("ShaderNodeSeparateColor")
    mx1 = nt.nodes.new("ShaderNodeMath"); mx1.operation = "MAXIMUM"
    mx2 = nt.nodes.new("ShaderNodeMath"); mx2.operation = "MAXIMUM"
    gain = nt.nodes.new("ShaderNodeMath"); gain.operation = "MULTIPLY"; gain.use_clamp = True
    gain.inputs[1].default_value = 6.0  # black background -> transparent
    emi = nt.nodes.new("ShaderNodeEmission")
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    mix = nt.nodes.new("ShaderNodeMixShader")
    outn = nt.nodes.new("ShaderNodeOutputMaterial")
    lk = nt.links
    lk.new(tex.outputs["Color"], emi.inputs["Color"]); lk.new(tex.outputs["Color"], sep.inputs[0])
    lk.new(sep.outputs[0], mx1.inputs[0]); lk.new(sep.outputs[1], mx1.inputs[1])
    lk.new(mx1.outputs[0], mx2.inputs[0]); lk.new(sep.outputs[2], mx2.inputs[1])
    lk.new(mx2.outputs[0], gain.inputs[0]); lk.new(gain.outputs[0], mix.inputs[0])
    lk.new(tr.outputs[0], mix.inputs[1]); lk.new(emi.outputs[0], mix.inputs[2])
    lk.new(mix.outputs[0], outn.inputs["Surface"])
    mat.surface_render_method = "DITHERED"
    mat.diffuse_color = (1, 1, 1, 0.5)
    corners = [to_world(0, 0), to_world(width, 0), to_world(width, height), to_world(0, height)]
    me = bpy.data.meshes.new(obj_name)
    me.from_pydata([(c.x, REF_DEPTH, c.z) for c in corners], [], [(3, 2, 1, 0)])
    uv = me.uv_layers.new()
    for li, xy in zip(range(4), [(0, 0), (1, 0), (1, 1), (0, 1)]):
        uv.data[li].uv = xy
    me.materials.append(mat)
    obj = bpy.data.objects.get(obj_name)
    if obj:
        old = obj.data; obj.data = me; bpy.data.meshes.remove(old)
    else:
        obj = bpy.data.objects.new(obj_name, me)
        bpy.context.scene.collection.objects.link(obj)
    me.name = obj_name
    obj.visible_shadow = False
    obj.hide_select = True
    return obj


# ---------- main ----------
def main(anim):
    name = Path(anim).stem
    tmp = cfg_path("TEMP_DIR") / name
    frames = json.loads((cfg_path("POSES_DIR") / f"{name}.json").read_text(encoding="utf-8"))
    corr = json.loads(cfg_path("CORRECTIONS").read_text(encoding="utf-8")).get(name, {})
    n = len(frames)
    arm = bpy.data.objects[ENV["BLENDER_ARMATURE"]]
    scene = bpy.context.scene
    for pb in arm.pose.bones:
        pb.matrix_basis = Matrix.Identity(4)
    bpy.context.view_layer.update()
    rig, remeasured = load_rig(arm)

    solved, k = solve_frames(frames, rig, corr)
    g = k["g"]
    a_px = solved[0]["hipmid"]

    def root_for(f, z0):
        h = solved[f]["hipmid"]
        return Vector(((h.x - a_px.x) * g, 0.0, (a_px.y - h.y) * g + z0)) - rig.hipmid

    # feet on the floor on frame 1
    basis, loc = pose_frame(rig, solved[0], finger_curl(rig, solved[0]), root_for(0, rig.hipmid.z))
    apply_basis(arm, rig, basis, loc)
    bpy.context.view_layer.update()
    mw = arm.matrix_world
    balls = (rig.B["ball_r"], rig.B["ball_l"])
    ball_z = min((mw @ arm.pose.bones[b].head).z for b in balls)
    z0 = rig.hipmid.z + (rig.J["ball_r"].z - ball_z)

    # new action
    old = bpy.data.actions.get(name)
    if old:
        bpy.data.actions.remove(old)
    arm.animation_data_create()
    act = bpy.data.actions.new(name)
    act.use_fake_user = True  # so it isn't lost when another action is assigned
    arm.animation_data.action = act

    report, prevq = [], {}
    p2d = [[Vector(fr["people"][0]["pose_keypoints_2d"][i * 3:i * 3 + 2]) for i in range(18)] for fr in frames]
    for f in range(n):
        if f:  # forearm continuity (hand_rotation): angle reached on the previous frame
            solved[f]["prev_forearm"] = solved[f - 1].get("forearm_deg", {})
        basis, loc = pose_frame(rig, solved[f], finger_curl(rig, solved[f]), root_for(f, z0))
        for b, q in basis.items():  # quaternion continuity (no turns the long way around)
            if b in prevq and q.dot(prevq[b]) < 0:
                q.negate()
            prevq[b] = q
        apply_basis(arm, rig, basis, loc)
        for b in basis:
            arm.pose.bones[b].keyframe_insert("rotation_quaternion", frame=f + 1, group=b)
        arm.pose.bones[rig.B["pelvis"]].keyframe_insert("location", frame=f + 1, group=rig.B["pelvis"])
        bpy.context.view_layer.update()
        err = angle_errors(arm, rig, p2d[f])
        s = solved[f]
        report.append({"frame": f + 1, "facing": s["facing"], "yaw_chest": s["yaw_chest"],
                       "chest_mirror": s["chest_mirror"],
                       "yaw_pelvis": s["yaw_pelvis"], "signs": s["signs"], "collisions_cm": s["collisions"],
                       "rom_excess_deg": s["rom"],
                       "clavicle_elev_deg": s["clav_elev"],  # + raises the shoulder, - lowers it
                       "hands": {x: s["limbs"][f"hand_{x}"][0] for x in "rl"},
                       # dorsum relative to the elbow tip: -5 max supination, 85 neutral, 170 max pronation
                       "forearm_deg": s.get("forearm_deg"),
                       "err_max": max(err.values()) if err else 0, "err": err})

    scene.frame_start, scene.frame_end = 1, n
    scene.frame_set(1)
    video = bpy.data.scenes.get("Video")  # video editor scene, if it exists
    if video and video.sequence_editor:
        video.frame_start, video.frame_end = 1, n
        for st in video.sequence_editor.strips_all:
            if st.type == "SCENE" and st.scene == scene:
                st.frame_start = 1
                st.frame_final_duration = n

    canvas = frames[0]
    reference_plane(name, tmp, n, canvas["canvas_width"], canvas["canvas_height"],
                    lambda px, py: Vector(((px - a_px.x) * g, 0, (a_px.y - py) * g + z0)))
    if bpy.app.background:
        bpy.ops.wm.save_mainfile()
    return {"name": name, "frames": n, "rig_remeasured": remeasured,
            "scale_m_per_px": {kk: round(v, 5) for kk, v in k.items()},
            "radii_m": {kk: round(v, 3) for kk, v in rig.radius.items()},
            "z_hip": round(z0, 3), "report": report}


if __name__ == "__main__":
    args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    if len(args) != 1:
        raise SystemExit(__doc__)
    REPORT = main(args[0])
    if bpy.app.background:
        print(json.dumps(REPORT, indent=1, default=str))
