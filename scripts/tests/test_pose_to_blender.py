"""Checks the Blender animation against the corrected 2D pose (what overlay_NN.png shows).

Runs INSIDE Blender, with the action already created by pose_to_blender.py:
    import runpy, sys
    sys.argv = ["test_pose_to_blender.py", "refs/Ryu-hadoken.webp"]
    g = runpy.run_path(r"<root>/scripts/tests/test_pose_to_blender.py", run_name="__main__"); g["RESULT"]

For each frame it projects the model's joints onto the sprite view (the Ref_<name> plane holds the
px <-> world mapping) and compares them with the JSON points:
  - 2D direction of each bone (upper arm, forearm, thigh, shin): fails if it differs by more than ANG_TOL degrees;
  - position of the shoulder midpoint, hips, knees and ankles: fails if it is more than TOL × leg length
    (px) away (not each shoulder separately: Ryu has wider shoulders than Quinn);
  - roll of the upper arm, forearm, hand, thigh, shin or foot about its own axis between two frames: fails if it
    exceeds ROLL_MAX. The direction can jump (the sprite skips in-betweens) but the twist is decided by the script,
    and a half turn of the hand in 1/60 s isn't human.
Elbows and wrists aren't compared by position: the sprite and the model have different proportions (Ryu's
forearm is as long as his shin; Quinn's is 63%), so the model copies directions, not reach.
RESULT still includes each wrist's distance (`reach_px`) to show how far off it is.
Doesn't modify the scene (returns to the frame it was on).
Leaves temp/<name>/check3d_NN.png: overlay_NN.png + the model's skeleton projected in white.
"""
import json, sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # scripts/
import importlib
import extract_pose  # noqa: E402
importlib.reload(extract_pose)
ENV, cfg_path = extract_pose.ENV, extract_pose.cfg_path

TOL = 0.12  # fraction of the leg length in px (≈ 12 px for a 100 px leg)
ANG_TOL = 12  # degrees
ROLL_MAX = 60  # max degrees a bone may roll about its own axis between frames (at 60 fps)
ROLL_BONES = ("upperarm", "lowerarm", "hand", "thigh", "calf", "foot")
POS_CHECK = (8, 9, 10, 11, 12, 13)  # hips, knees, ankles (+ shoulder midpoint)
LIMB_BONES = {"upper arm R": (2, 3), "forearm R": (3, 4), "upper arm L": (5, 6), "forearm L": (6, 7),
              "thigh R": (8, 9), "shin R": (9, 10), "thigh L": (11, 12), "shin L": (12, 13)}
JOINTS = {2: "upperarm_r", 3: "lowerarm_r", 4: "hand_r", 5: "upperarm_l", 6: "lowerarm_l", 7: "hand_l",
          8: "thigh_r", 9: "calf_r", 10: "foot_r", 11: "thigh_l", 12: "calf_l", 13: "foot_l"}
NAMES = {2: "RSho", 3: "RElb", 4: "RWri", 5: "LSho", 6: "LElb", 7: "LWri",
         8: "RHip", 9: "RKnee", 10: "RAnk", 11: "LHip", 12: "LKnee", 13: "LAnk"}
BONES_2D = [(2, 3), (3, 4), (5, 6), (6, 7), (2, 5), (8, 9), (9, 10), (11, 12), (12, 13), (8, 11)]


def draw_line(img, a, b, color):
    h, w = img.shape[:2]
    for t in np.linspace(0, 1, int(max(abs(b[0] - a[0]), abs(b[1] - a[1]))) * 2 + 2):
        x, y = int(round(a[0] + (b[0] - a[0]) * t)), int(round(a[1] + (b[1] - a[1]) * t))
        if 0 <= x < w and 0 <= y < h:
            img[y, x] = color


def test(name):
    tmp = cfg_path("TEMP_DIR") / name
    frames = json.loads((cfg_path("POSES_DIR") / f"{name}.json").read_text(encoding="utf-8"))
    bones = json.loads(cfg_path("RIG_PROFILE").read_text(encoding="utf-8"))["bones"]
    arm = bpy.data.objects[ENV["BLENDER_ARMATURE"]]
    ref = bpy.data.objects[f"Ref_{name}"]
    W, H = frames[0]["canvas_width"], frames[0]["canvas_height"]
    # plane corners: px (0,0), (W,0), (W,H), (0,H) -> world
    c = [ref.matrix_world @ v.co for v in ref.data.vertices]
    to_px = lambda p: ((p.x - c[0].x) / (c[1].x - c[0].x) * W, (p.z - c[0].z) / (c[3].z - c[0].z) * H)

    P = [[fr["people"][0]["pose_keypoints_2d"][i * 3:i * 3 + 2] for i in range(18)] for fr in frames]
    legs = sorted(max(np.hypot(*np.subtract(p[a], p[b])) + np.hypot(*np.subtract(p[b], p[d]))
                      for a, b, d in ((8, 9, 10), (11, 12, 13))) for p in P)
    tol = TOL * legs[int(len(legs) * 0.75)]

    sc, keep = bpy.context.scene, bpy.context.scene.frame_current
    mw, rows, fails = arm.matrix_world, [], []
    roll_bones = [bones[f"{b}_{s}"] for b in ROLL_BONES for s in "rl"]
    prev_rot = {}
    try:
        for n in range(1, len(frames) + 1):
            sc.frame_set(n)
            rolls = {}
            for b in roll_bones:  # roll about its own axis relative to the previous frame
                M = (mw @ arm.pose.bones[b].matrix).to_3x3().normalized()
                if b in prev_rot:
                    M0 = prev_rot[b]
                    y0, y1 = M0.col[1], M.col[1]
                    x0 = y0.rotation_difference(y1) @ M0.col[0]  # previous X axis, carried to the current direction
                    # if the bone also changed direction a lot (the sprite skipped in-betweens), allow more
                    rolls[b] = (round(float(np.degrees(x0.angle(M.col[0])))),
                                ROLL_MAX + round(float(np.degrees(y0.angle(y1)))))
                prev_rot[b] = M
            fails += [f"frame {n - 1:02d}->{n:02d}: {b} rolls {r}° about its axis (> {lim})"
                      for b, (r, lim) in rolls.items() if r > lim]
            rolls = {b: r for b, (r, _) in rolls.items()}
            model = {i: to_px(mw @ arm.pose.bones[bones[b]].head) for i, b in JOINTS.items()}
            p = P[n - 1]
            dist = lambda i: round(float(np.hypot(model[i][0] - p[i][0], model[i][1] - p[i][1])))
            pos = {NAMES[i]: dist(i) for i in POS_CHECK}
            neck_m = np.add(model[2], model[5]) / 2  # shoulders: only their midpoint (the model's width differs)
            neck_s = np.add(p[2], p[5]) / 2
            pos["neck"] = round(float(np.hypot(*(neck_m - neck_s))))
            ang = {}
            for label, (a, b) in LIMB_BONES.items():
                d2 = np.subtract(p[b], p[a])
                if np.hypot(*d2) > 6:  # very short 2D segments have no reliable angle
                    dm = np.subtract(model[b], model[a])
                    e = np.degrees(np.arctan2(dm[1], dm[0]) - np.arctan2(d2[1], d2[0]))
                    ang[label] = round(float(abs((e + 180) % 360 - 180)))
            rows.append({"frame": n, "pos_px": pos, "ang_deg": ang, "reach_px": {"RWri": dist(4), "LWri": dist(7)},
                         "roll_deg": rolls})
            fails += [f"frame {n:02d}: {k} {v} px from the sprite (> {tol:.0f})" for k, v in pos.items() if v > tol]
            fails += [f"frame {n:02d}: {k} off by {v}° (> {ANG_TOL})" for k, v in ang.items() if v > ANG_TOL]
            # image: overlay + the model's skeleton in white
            src = tmp / f"overlay_{n:02d}.png"
            if src.exists():
                im = bpy.data.images.load(str(src), check_existing=False)
                w, h = im.size
                img = np.array(im.pixels[:], dtype=np.float32).reshape(h, w, 4)[::-1].copy()
                bpy.data.images.remove(im)
                for a, b in BONES_2D:
                    draw_line(img, model[a], model[b], (1, 1, 1, 1))
                for i in JOINTS:
                    draw_line(img, (model[i][0] - 2, model[i][1]), (model[i][0] + 2, model[i][1]), (1, 1, 1, 1))
                    draw_line(img, (model[i][0], model[i][1] - 2), (model[i][0], model[i][1] + 2), (1, 1, 1, 1))
                out = bpy.data.images.new("check3d", w, h, alpha=True)
                out.pixels[:] = img[::-1].ravel()
                out.filepath_raw = str(tmp / f"check3d_{n:02d}.png")
                out.file_format = "PNG"
                out.save()
                bpy.data.images.remove(out)
    finally:
        sc.frame_set(keep)
    return {"name": name, "tol_px": round(tol), "ok": not fails, "fails": fails, "frames": rows}


if __name__ == "__main__":
    args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    if len(args) != 1:
        raise SystemExit(__doc__)
    RESULT = test(Path(args[0]).stem)
    if bpy.app.background:
        print(json.dumps(RESULT, indent=1))
        sys.exit(0 if RESULT["ok"] else 1)
