"""Corrects the pose extracted by extract_pose.py and draws the corrected PNGs.

Usage:  python scripts/fix_pose.py refs/Ryu-hadoken.webp
Reads:  <TEMP_DIR>/<name>/<name>_original.json, <CORRECTIONS>["<name>"]
Output: <POSES_DIR>/<name>.json, <TEMP_DIR>/<name>/fixed_NN.png
Configuration: .env in the project root.

corrections.json: {"<name>": {"body": {"<frame>": {"<point>": [x, y]}}, "feet": {...},
                               "swap": {"<frame>": ["arms" | "legs" | "lower_legs" | "head"]},
                               "dorsum" | "elbow" | "knee": {"<frame or range 5-6>": {"r": [x, y, z], "l": ...}}}}
  3D vectors read from the sprite (anatomical L/R), in camera coordinates: x screen right,
  y up, z toward the camera; no need to normalize. dorsum: where the back of the hand faces;
  elbow: where the tip of the elbow points; knee: where the kneecap points. They are copied to the JSON
  ("hand_right_dorsum", "elbow_left_dir", "knee_right_dir", ...) and used by pose_to_blender.py.
  Coordinates measured by eye on temp/<name>/src_NN.png; frames start at 1. Coordinates
  use the model's labels; "swap" is applied afterwards and exchanges R/L so the anatomy
  is consistent across the animation (legs includes hips, lower_legs doesn't; both include feet).
  OpenPose 18: 0 nose 1 neck 2 RSho 3 RElb 4 RWri 5 LSho 6 LElb 7 LWri 8 RHip 9 RKnee 10 RAnk
               11 LHip 12 LKnee 13 LAnk 14 REye 15 LEye 16 REar 17 LEar
  foot:        0 L big toe 1 L small toe 2 L heel 3 R big toe 4 R small toe 5 R heel

Automatic rules on every frame: neck = midpoint of the shoulders; body and feet with
confidence >= 0.5; hands swapped if they sit on the opposite wrist (SDPose labels by screen
side) or moved if they sit on the other fist; stray fingers and face are left alone / dropped.
"""
import json, math, statistics, sys
from pathlib import Path

from extract_pose import ENV, ROOT, cfg_path, download, node, run, upload

MOVED, KEPT = 0.9, 0.5  # confidence for moved points / minimum for kept points
SWAPS = {"arms": [(2, 5), (3, 6), (4, 7)], "legs": [(8, 11), (9, 12), (10, 13)],
         "lower_legs": [(9, 12), (10, 13)], "head": [(14, 15), (16, 17)]}
# rigid distances (R and L share a length): in 2D foreshortening only shortens them, never lengthens
BONES = {"upper arm": [(2, 3), (5, 6)], "forearm": [(3, 4), (6, 7)], "thigh": [(8, 9), (11, 12)],
         "shin": [(9, 10), (12, 13)], "torso": [(2, 8), (5, 11)], "shoulders": [(2, 5)], "hips": [(8, 11)]}
LONG = 1.3   # warn if a distance exceeds 1.3 × its p75 over the animation
# 3D vectors read from the sprite (corrections.json) -> key in the pose JSON ({} = right / left)
NORMALS = {"dorsum": "hand_{}_dorsum", "elbow": "elbow_{}_dir", "knee": "knee_{}_dir"}


def pts(flat):
    return [list(flat[i:i + 3]) for i in range(0, len(flat), 3)]


def flat(p):
    return [v for q in p for v in q]


def apply(p, fixes):
    for i, q in enumerate(p):
        if i in fixes:
            q[:] = [*fixes[i], MOVED]
        else:
            q[2] = max(q[2], KEPT)


def fix_hand(hand, wrist, elbow, other_wrist):
    """Anchors the hand to its wrist. If its main cluster of points is on the other fist (closer
    to the other wrist, or >45 px from its own) or the model didn't see it (mean confidence < 0.25),
    moves it; stray points outside the cluster -> conf 0."""
    unseen = statistics.mean(q[2] for q in hand) < 0.25
    mx = statistics.median(q[0] for q in hand)
    my = statistics.median(q[1] for q in hand)
    cluster = [q for q in hand if math.dist(q[:2], (mx, my)) < 45]
    cx = sum(q[0] for q in cluster) / len(cluster)
    cy = sum(q[1] for q in cluster) / len(cluster)
    own, other = math.dist((cx, cy), wrist), math.dist((cx, cy), other_wrist)
    moved = own > 45 or other < own or unseen
    off = (0, 0)
    if moved:
        d = math.dist(wrist, elbow) or 1
        tx = wrist[0] + 10 * (wrist[0] - elbow[0]) / d  # center of the fist: 10 px past the wrist
        ty = wrist[1] + 10 * (wrist[1] - elbow[1]) / d
        off = (tx - cx, ty - cy)
    for q in hand:
        if any(q is c for c in cluster):
            q[0] += off[0]; q[1] += off[1]; q[2] = MOVED if moved else max(q[2], KEPT)
        else:
            q[2] = 0.0
    if moved or not any(hand[0] is c for c in cluster):
        hand[0][:] = [wrist[0], wrist[1], MOVED]
    return moved


def frame_range(key):
    a, _, b = str(key).partition("-")
    return range(int(a), int(b or a) + 1)


def fix_frames(frames, body_fix, feet_fix, swaps, normals=None):
    log = []
    for n, fr in enumerate(frames, 1):
        person = fr["people"][0]
        for kind, per_frame in (normals or {}).items():  # dorsum / elbow / knee: 3D data read from the sprite
            for s, side in (("r", "right"), ("l", "left")):
                if s in per_frame.get(n, {}):
                    person[NORMALS[kind].format(side)] = per_frame[n][s]
        body = pts(person["pose_keypoints_2d"])
        apply(body, body_fix.get(n, {}))
        feet = pts(person["foot_keypoints_2d"])
        apply(feet, feet_fix.get(n, {}))
        for group in swaps.get(n, []):
            for a, b in SWAPS[group]:
                body[a], body[b] = body[b], body[a]
            if "legs" in group:
                feet = feet[3:] + feet[:3]
        person["foot_keypoints_2d"] = flat(feet)
        body[1][:] = [(body[2][0] + body[5][0]) / 2, (body[2][1] + body[5][1]) / 2,
                      max(KEPT, min(body[2][2], body[5][2]))]  # neck = midpoint of the shoulders
        person["pose_keypoints_2d"] = flat(body)

        hr, hl = pts(person["hand_right_keypoints_2d"]), pts(person["hand_left_keypoints_2d"])
        c = lambda h: (statistics.median(q[0] for q in h), statistics.median(q[1] for q in h))
        if (math.dist(c(hr), body[7][:2]) < math.dist(c(hr), body[4][:2])
                and math.dist(c(hl), body[4][:2]) < math.dist(c(hl), body[7][:2])):
            person["hand_right_keypoints_2d"], person["hand_left_keypoints_2d"] = flat(hl), flat(hr)
            log.append(f"frame {n:02d}: R/L hands swapped")
        for key, w, e, o in (("hand_right_keypoints_2d", 4, 3, 7), ("hand_left_keypoints_2d", 7, 6, 4)):
            hand = pts(person[key])
            if fix_hand(hand, body[w][:2], body[e][:2], body[o][:2]):
                log.append(f"frame {n:02d}: {key[:-13]} moved")
            person[key] = flat(hand)

    # self-check: 18 body points + 6 foot points always visible (>= the drawing's 0.25 threshold)
    for n, fr in enumerate(frames, 1):
        p = fr["people"][0]
        assert all(c >= 0.25 for c in p["pose_keypoints_2d"][2::3]), f"frame {n}: incomplete body"
        assert all(c >= 0.25 for c in p["foot_keypoints_2d"][2::3]), f"frame {n}: incomplete feet"
    return log


def check(frames):
    """Generic 2D warning (doesn't correct): bones longer than possible. Points with confidence
    < 0.25 are ignored. (No jump check: sprites skip in-betweens and it gave false positives.)"""
    body = [pts(fr["people"][0]["pose_keypoints_2d"]) for fr in frames]
    ok = lambda p, *ix: all(p[i][2] >= 0.25 for i in ix)
    warn = []
    for bone, pairs in BONES.items():
        ls = [(n, a, b, math.dist(p[a][:2], p[b][:2]))
              for n, p in enumerate(body, 1) for a, b in pairs if ok(p, a, b)]
        ref = statistics.quantiles([l for *_, l in ls], n=4)[2]
        warn += [(n, f"{bone} {a}-{b} is {l:.0f} px = {l / ref:.0%} of usual ({ref:.0f})")
                 for n, a, b, l in ls if l > LONG * ref]
    return [f"frame {n:02d}: {t}" for n, t in sorted(warn)]


def main(anim):
    name = Path(anim).stem
    tmp = cfg_path("TEMP_DIR") / name
    original = (tmp / f"{name}_original.json").read_text(encoding="utf-8")
    frames = json.loads(original)

    corr = json.loads(cfg_path("CORRECTIONS").read_text(encoding="utf-8")).get(name)
    if corr is None:
        print(f"warning: '{name}' is not in corrections.json; only the automatic rules are applied")
    to_int = lambda d: {int(f): {int(i): tuple(xy) for i, xy in p.items()} for f, p in d.items()}
    body_fix, feet_fix = to_int((corr or {}).get("body", {})), to_int((corr or {}).get("feet", {}))
    swaps = {int(f): g for f, g in (corr or {}).get("swap", {}).items()}
    normals = {kind: {f: v for k, v in (corr or {}).get(kind, {}).items() for f in frame_range(k)}
               for kind in NORMALS}
    bad = [(kind, f) for kind, d in normals.items() for f, v in d.items()
           for xyz in v.values() if len(xyz) != 3 or not any(xyz)]
    if bad:
        sys.exit(f"invalid vector in {sorted(set(bad))}: expected a non-zero [x, y, z]")
    extra = sorted(f for f in {*body_fix, *feet_fix, *swaps, *(f for d in normals.values() for f in d)}
                   if not 1 <= f <= len(frames))
    if extra:
        sys.exit(f"corrections.json has frames {extra} but the animation has {len(frames)}")
    bad = {g for gs in swaps.values() for g in gs} - SWAPS.keys()
    if bad:
        sys.exit(f"unknown swap {bad}; valid: {list(SWAPS)}")

    print("\n".join(fix_frames(frames, body_fix, feet_fix, swaps, normals)))
    for tag, fr in (("original", json.loads(original)), ("corrected", frames)):
        w = check(fr)
        print(f"2D warnings ({tag}): {len(w)}" + "".join(f"\n  {x}" for x in w))
    text = json.dumps(frames)
    out = cfg_path("POSES_DIR") / f"{name}.json"
    out.write_text(text, encoding="utf-8")

    wf = json.loads(cfg_path("WORKFLOW_DRAW").read_text(encoding="utf-8"))
    wf[node(wf, "huchenlei.LoadOpenposeJSON")]["inputs"]["json_str"] = text
    save = node(wf, "SaveImage")
    wf[save]["inputs"]["filename_prefix"] = f"{ENV['COMFY_SUBFOLDER']}/{name}_fixed"
    # overlay for checking at a glance: the sprite loaded and resized with the same nodes as the
    # extraction (same coordinates as the JSON) at 40% + the drawn pose at 60%
    anim = Path(anim).resolve()
    upload(anim)
    ex = json.loads(cfg_path("WORKFLOW_EXTRACT").read_text(encoding="utf-8"))
    load, resize = node(ex, "LoadImage"), node(ex, "ResizeImageMaskNode")
    wf["src_load"] = {"class_type": "LoadImage", "inputs": {**ex[load]["inputs"], "image": anim.name}}
    wf["src_resize"] = {"class_type": "ResizeImageMaskNode",
                        "inputs": {k: (["src_load", v[1]] if isinstance(v, list) and v[0] == load else v)
                                   for k, v in ex[resize]["inputs"].items()}}
    wf["overlay"] = {"class_type": "ImageBlend", "inputs": {"image1": ["src_resize", 0],
                                                            "image2": wf[save]["inputs"]["images"],
                                                            "blend_factor": 0.6, "blend_mode": "normal"}}
    wf["overlay_out"] = {"class_type": "PreviewImage", "inputs": {"images": ["overlay", 0]}}
    outputs = run(wf)
    n = download(outputs[save]["images"], tmp, "fixed")
    download(outputs["overlay_out"]["images"], tmp, "overlay")
    print(f"{name}: {len(frames)} frames corrected -> {out.relative_to(ROOT).as_posix()}, "
          f"{tmp.relative_to(ROOT).as_posix()}/fixed_NN.png and overlay_NN.png ({n})")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
