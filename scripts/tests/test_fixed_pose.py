"""Checks the corrected pose (poses/<name>.json) against the sprite (temp/<name>/src_NN.png).

Usage:  python scripts/tests/test_fixed_pose.py refs/Ryu-hadoken.webp
Fails (exit 1) if in any frame:
  - a body point (18) or foot point (6) has confidence < 0.25 (it wouldn't be drawn);
  - a bone looks longer than possible (fix_pose warnings: foreshortening only shortens);
  - a body point, foot point or hand center falls outside the character: in src_NN.png the background
    is black, so a point with no colored pixel within RADIUS px is misplaced;
  - a hand is more than HAND_GAP px from its wrist.
"""
import json, math, struct, sys, zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # scripts/
from extract_pose import cfg_path
from fix_pose import check, pts

BG = 20        # max(R, G, B) below this = background
RADIUS = 4     # px of tolerance around the point
HAND_GAP = 25  # max px between the hand center and its wrist
BODY = ["nose", "neck", "RSho", "RElb", "RWri", "LSho", "LElb", "LWri", "RHip", "RKnee", "RAnk",
        "LHip", "LKnee", "LAnk", "REye", "LEye", "REar", "LEar"]
FOOT = ["L big toe", "L small toe", "L heel", "R big toe", "R small toe", "R heel"]


def read_png(path):
    """8-bit non-interlaced PNG -> (width, height, byte rows, bytes per pixel). Stdlib only."""
    data, pos, idat = path.read_bytes(), 8, b""
    while pos < len(data):
        n, kind = struct.unpack(">I4s", data[pos:pos + 8])
        body = data[pos + 8:pos + 8 + n]
        pos += 12 + n
        if kind == b"IHDR":
            w, h, depth, ctype = struct.unpack(">IIBB", body[:10])
            assert depth == 8 and body[12] == 0, f"{path.name}: unsupported PNG"
        elif kind == b"IDAT":
            idat += body
    bpp = {0: 1, 2: 3, 4: 2, 6: 4}[ctype]
    raw, stride, rows, prev = zlib.decompress(idat), w * bpp, [], bytearray(w * bpp)
    for y in range(h):
        f, row = raw[y * (stride + 1)], bytearray(raw[y * (stride + 1) + 1:(y + 1) * (stride + 1)])
        for i in range(stride):
            a = row[i - bpp] if i >= bpp else 0
            b, c = prev[i], (prev[i - bpp] if i >= bpp else 0)
            if f == 1:
                row[i] = (row[i] + a) & 255
            elif f == 2:
                row[i] = (row[i] + b) & 255
            elif f == 3:
                row[i] = (row[i] + (a + b) // 2) & 255
            elif f == 4:
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                row[i] = (row[i] + (a if pa <= pb and pa <= pc else b if pb <= pc else c)) & 255
        rows.append(row)
        prev = row
    return w, h, rows, min(bpp, 3)


def on_character(img, x, y):
    w, h, rows, bpp = img
    for yy in range(max(0, round(y) - RADIUS), min(h, round(y) + RADIUS + 1)):
        for xx in range(max(0, round(x) - RADIUS), min(w, round(x) + RADIUS + 1)):
            px = rows[yy][xx * bpp:xx * bpp + bpp] if bpp >= 3 else rows[yy][xx:xx + 1]
            if max(px) > BG:
                return True
    return False


def test(name):
    tmp = cfg_path("TEMP_DIR") / name
    frames = json.loads((cfg_path("POSES_DIR") / f"{name}.json").read_text(encoding="utf-8"))
    fails = [f"length: {w}" for w in check(frames)]
    for n, fr in enumerate(frames, 1):
        person = fr["people"][0]
        body, feet = pts(person["pose_keypoints_2d"]), pts(person["foot_keypoints_2d"])
        img = read_png(tmp / f"src_{n:02d}.png")
        for names, group in ((BODY, body), (FOOT, feet)):
            for label, (x, y, c) in zip(names, group):
                if c < 0.25:
                    fails.append(f"frame {n:02d}: {label} with confidence {c:.2f} (< 0.25)")
                elif not on_character(img, x, y):
                    fails.append(f"frame {n:02d}: {label} ({x:.0f},{y:.0f}) outside the character")
        for side, wrist in (("right", 4), ("left", 7)):
            hand = [q for q in pts(person[f"hand_{side}_keypoints_2d"]) if q[2] >= 0.25]
            if not hand:
                fails.append(f"frame {n:02d}: {side} hand has no visible points")
                continue
            cx, cy = sum(q[0] for q in hand) / len(hand), sum(q[1] for q in hand) / len(hand)
            if not on_character(img, cx, cy):
                fails.append(f"frame {n:02d}: {side} hand ({cx:.0f},{cy:.0f}) outside the character")
            gap = math.dist((cx, cy), body[wrist][:2])
            if gap > HAND_GAP:
                fails.append(f"frame {n:02d}: {side} hand {gap:.0f} px from its wrist (> {HAND_GAP})")
    return len(frames), fails


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    name = Path(sys.argv[1]).stem
    n, fails = test(name)
    print("\n".join(fails) if fails else f"{name}: OK ({n} frames)")
    sys.exit(1 if fails else 0)
