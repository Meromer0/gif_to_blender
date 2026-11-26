# Blender — pose extraction from sprites

Pipeline that extracts OpenPose poses (body, hands and feet) from sprite animations (`.webp` / `.gif`)
with SDPose in ComfyUI, corrects them and gets them ready for the next step (rig in Blender).

## Configuration and paths

All paths are relative to the project root. The variables live in [.env](.env) and the scripts read them from there;
to change a path or the server, edit `.env`, not the scripts. Relative paths in `.env` are resolved from the root.

| What | `.env` variable | Current value |
|---|---|---|
| ComfyUI server | `COMFY_URL` | `http://127.0.0.1:8000` (not 8188) |
| ComfyUI output (`--output-directory`) | `COMFY_OUTPUT_DIR` | absolute path, outside the project |
| Workflows' subfolder in that output | `COMFY_SUBFOLDER` | `Poses` |
| Final JSON (the only thing that matters) | `POSES_DIR` | `poses/` → `poses/<name>.json` |
| Working images and backups | `TEMP_DIR` | `temp/` → `temp/<name>/` |
| Corrections (working file, edited constantly) | `CORRECTIONS` | `temp/corrections.json` |
| Extraction workflow | `WORKFLOW_EXTRACT` | `utility_sdpose_ood_gif2pose.json` (`utility_sdpose_ood_vid2pose.json` for video, not yet supported by `extract_pose.py`) |
| Workflow for drawing from JSON | `WORKFLOW_DRAW` | `utility_keypoint_to_pose.json` |
| Armature to animate in Blender | `BLENDER_ARMATURE` | `root` |
| Rig profile (bones + measurements) | `RIG_PROFILE` | `scripts/rig_profile.json` |

Input animations: `refs/<name>.webp` or `.gif` (passed as an argument). Scripts: `scripts/`.

## Process

1. **Extract**: `python scripts/extract_pose.py refs/<name>.webp`
   Leaves `poses/<name>.json` and, in `temp/<name>/`: `<name>_original.json` (uncorrected),
   `frame_NN.png` (detected pose) and `src_NN.png` (original frame, same size and coordinates as the JSON).
   The number of frames comes from what ComfyUI returns.
2. **Review**: compare `src_NN.png` with `frame_NN.png` and read the JSON keypoints
   (with Grep/Read; the JSON is one long line). Look in every frame for:
   - body points that are missing or have confidence < 0.25,
   - duplicated points (one arm or leg copied on top of the other),
   - points out of their anatomical place (face far from the neck, hip on the chest, knee on the foot),
   - **L/R sides inconsistent between frames** (see below).
3. **Correct**: write in `temp/corrections.json`, under `"<name>"`, the coordinates measured by eye
   on `src_NN.png` and the side swaps.
4. **Apply and draw**: `python scripts/fix_pose.py refs/<name>.webp`
   Always starts from `<name>_original.json` (can be re-run), writes `poses/<name>.json`
   and draws `temp/<name>/fixed_NN.png` and `overlay_NN.png` (dimmed sprite + corrected pose on top).
5. **Verify**: `python scripts/tests/test_fixed_pose.py refs/<name>.webp` (confidences, impossible bones, points
   outside the character in `src_NN.png`, hands far from their wrist) and look at the `overlay_NN.png`; iterate 3–4 times.
6. **Move to 3D in Blender** (with `AnimationTest.blend` open, via MCP):
   ```python
   import runpy, sys
   sys.argv = ["pose_to_blender.py", "refs/<name>.webp"]
   g = runpy.run_path(r"<root>/scripts/pose_to_blender.py", run_name="__main__"); g["REPORT"]
   ```
   Creates the action `<name>` on the armature (`BLENDER_ARMATURE`), sets the frame range (and the `Video` scene)
   and leaves the plane `Ref_<name>` with the sprite behind the model. Doesn't save the `.blend` (except in `--background`).
7. **Review the 3D**: run `scripts/tests/test_pose_to_blender.py` in Blender the same way as step 6 (`g["RESULT"]`):
   2D direction of each bone vs the sprite, position of neck/hips/knees/ankles, and roll of each bone about its
   axis between frames (> 60° + change of direction = fail). Leaves `temp/<name>/check3d_NN.png` (overlay + the
   model's skeleton in white). Elbows and wrists aren't compared by position: the proportions differ (the forearm
   of the Ryu sprite is as long as his shin, Quinn's is 63%); `reach_px` says how far off each hand is.
   The `REPORT` has, per frame, the torso orientation, chosen depth signs and collisions (cm).
   The camera view always matches the sprite (by construction): review from other angles (top, 3/4)
   with temporary renders, looking for limbs inside the body, depth jumps between frames and twists.
   Correct with `pose3d` in `corrections.json` and re-run.

## 3D: pose_to_blender.py

- **Rig**: `RIG_PROFILE` (`scripts/rig_profile.json`) = `bones` (which bone fills each role; defaults to the Unreal
  mannequin, edit only if another model uses different names) + `measures` (body lengths, widths, radii measured on
  the mesh). The measurements are recomputed automatically if the model's signature changes: don't edit them by hand.
- **Method**: depth from bone length (±√(L²−l²)), per-bone scale calibrated on its longest frame, torso
  oriented by shoulder/hip width (requires consistent L/R) and the nose. Arms and legs are solved in
  pairs (16 depth-sign combinations) with: anatomical hinge, sagittal plane, continuity, body volume
  (elliptic torso + capsules; the hand may rest on it if the hands are together), collision between twins,
  **balance** (midpoint of the feet under the torso) and **hands together in 2D ⇒ together in 3D**.
  Spine without invented sideways lean; limited upper arm/thigh twist. The **clavicle** brings the shoulder forward
  (up to 30°) according to how much the whole arm goes forward or across the body: without it, an arm crossing
  toward the opposite hip goes through the torso. It also **raises or lowers** (−10°..+30°) to give the sprite's
  shoulder height difference that the chest doesn't explain (when crouching and reaching forward one shoulder drops;
  the spine doesn't lean sideways). **Continuity** between frames: direction of the segments and bend plane of the
  elbow/knee (otherwise the elbow "flips" and the hand turns half a turn in one frame).
  Per-bone scale calibrated with the max length **excluding** the ones the 2D warning flags (> 1.3× p75).
- Human **range of motion (ROM)** as a cost: shoulder/hip with max elevation by direction (tables
  `ROM_SHOULDER`/`ROM_HIP`), elbow/knee with flexion ≤150° and "bending backwards" measured as an impossible rotation
  of the humerus (>±90°) or femur (>±50°); forearm: the back of the hand relative to the elbow tip, looking along the
  forearm and measured outward, goes from −5° (max supination) to 170° (max pronation), neutral ≈85° (`forearm`,
  clamped to the limit nearest the previous frame, never jumping from one limit to the other, and to ≤45° per frame;
  the inner arc is impossible); wrist flexion 75 / extension 70 / deviation 30 (`wrist`, only
  reported); foot within ±35° of where the kneecap points (`foot`); spine ≤45° of chest-pelvis turn
  (`spine`); elbow/knee that can't point as the data asks, beyond 30° (`elbow_dir`/`knee_dir`).
  The REPORT has `rom_excess_deg` per joint and `forearm_deg` (dorsum-elbow angle).
  If no option respects the ROM, suspect the data first (2D, or a misread dorsum in `corrections.json`), not
  the 3D: that's how a guard's dorsum read backwards was caught (it asked for 138° of pronation).
- **Chest and pelvis orientation**: besides the estimate, ±15°/±30° (chest) and ±10°/±20°/±40° (pelvis) are tried, plus
  the **mirrored** chest (same width, the other shoulder forward: the nose gives the sign and fails if the head faces one
  way and the chest turns the other, as in a wind-up). The lowest total cost wins (ROM, collisions, continuity, distance
  from the estimate, mirror). The **pelvis follows the torso**: every chest-pelvis turn costs (not only past the limit) and
  moving the pelvis away from its estimate costs half as much as the chest (hip keypoints are the least reliable);
  without this the chest turned alone and the hips stayed still or turned the wrong way. The L/R order of
  shoulders or hips seen in 2D is never inverted. The head follows the nose
  (≤70° relative to the chest, spread over the neck). `yaw_chest`/`yaw_pelvis` in `pose3d` fix them only if the
  search fails.
- **Nearly straight elbow** (<30° in 3D): the sprite's bend plane isn't reliable; the humerus turns toward the requested palm.
- **The script is generic**: nothing specific to one move goes in the code. What's particular to each action (chest
  orientation in a frame, depth of a joint, hand pose) goes as data in `pose3d`.
- When reviewing, compare with a 3D reference of the character (e.g. `refs/Ryu-neutral.webp`) and measure: center of the
  feet vs pelvis in depth, distance between hands, twists, REPORT collisions.
- **`pose3d`** in `corrections.json["<name>"]` (frame keys accept ranges `"7-12"`):
  `facing`, `widths` (front-view shoulder/hip width ÷ the character's leg length; Ryu: 0.75 / 0.40, measured on
  the tatsu's front views), `hands` (`fist`/`open`/`cup`/`push`, per hand with `{"r":..,"l":..}`),
  `frames` → `yaw_chest`, `yaw_pelvis` (0 = facing the camera, 90 = facing left), `depth` (`elbow_r`, `wrist_l`,
  `knee_r`, `ankle_l`: +1 = farther from the camera than the previous joint).
- **Classic hands**: use the information when it makes sense (hadouken `push`, shoryuken fist); in the tatsu it doesn't matter.
- **Back of the hand** (`dorsum` in `corrections.json`, not in `pose3d`: it's pose data and `fix_pose.py` copies it to the JSON
  as `hand_right_dorsum`/`hand_left_dorsum`): normal of the back of the hand per hand in camera coordinates (x right, y up,
  z toward the camera), read from the sprite. Together with the hand's direction it fixes the palm, also with a fist. Without
  data: a fist follows the forearm, `push` faces the palm to the torso's front. The hand's direction follows the forearm
  (the hand keypoints aren't reliable); only `push` bends the wrist. Only an explicit dorsum weighs in when choosing the
  arm's depth; a preset's palm is approximate and adapts (otherwise a preset can push the arm into the torso).
  The dorsum is in camera coordinates: don't use it for something relative to the torso (e.g. "palm toward the target" in a
  push, which `push` already gives), because it depends on the chest orientation the 3D picks. Careful with z: the sprite only
  shows x/y; choose z by thinking about where the arm points in 3D (a push in front of the chest ⇒ palm forward, not just left).
  In sprites, what look like fingers on a fist are usually the knuckles seen from behind.
- **Elbow tip / kneecap** (`elbow` / `knee` in `corrections.json`, same format as `dorsum`; to the JSON as
  `elbow_left_dir`, `knee_right_dir`, ...): where the olecranon / kneecap points (= upper segment minus
  lower). Resolves what the 2D doesn't say: whether the joint goes toward the camera or away (chooses the depth
  signs) and, with the limb nearly straight, which way it faces (turns humerus/femur). With the dorsum, it validates the
  forearm (`forearm` arc); with the knee, the foot. Key for limbs hidden by the body: the hidden elbow of a
  wind-up points opposite the visible one (the front one toward the target, the back one "cocked" back and up).
  The x/y must match the 2D "V" (otherwise also move the 2D point of the hidden elbow); z is reasoned out.
- **When in doubt about a body vector (dorsum, elbow, knee, chest...), ask the user where it points**
  before writing it, especially if the part is hidden and the context doesn't allow deducing it. A badly guessed vector
  drags the 3D into an unnatural pose (it happened with the hidden elbow in the hadouken wind-up); asking is cheaper
  than iterating renders.

## Result requirements

- **Always** the 18 body points, both hands and the feet, in every frame. Fingers and face detail can be lost.
- **Consistent anatomical L/R across the whole animation** (the rig needs it; an arm can't jump sides).

## corrections.json

```json
{"<name>": {
  "body": {"<frame>": {"<point>": [x, y]}},
  "feet": {"<frame>": {"<point>": [x, y]}},
  "swap": {"<frame>": ["arms" | "legs" | "lower_legs" | "head"]},
  "dorsum": {"<frame or range>": {"r": [x, y, z], "l": [x, y, z]}},
  "elbow": {...}, "knee": {...},
  "pose3d": {...}
}}
```
- Frames start at 1. Coordinates in the JSON's space (= `src_NN.png`).
- `body`/`feet` use the **model's** labels; `swap` is applied afterwards.
- `legs` swaps hips+knees+ankles+feet; `lower_legs` the same without hips; `arms` shoulders+elbows+wrists; `head` eyes+ears.
- OpenPose 18: 0 nose, 1 neck, 2 RSho, 3 RElb, 4 RWri, 5 LSho, 6 LElb, 7 LWri, 8 RHip, 9 RKnee, 10 RAnk, 11 LHip, 12 LKnee, 13 LAnk, 14 REye, 15 LEye, 16 REar, 17 LEar.
- foot: 0 L big toe, 1 L small toe, 2 L heel, 3 R big toe, 4 R small toe, 5 R heel.

## fix_pose.py automatic rules

- Neck = midpoint of the shoulders.
- Moved points: confidence 0.9; the rest of the body and feet: minimum 0.5.
- Hands: SDPose labels them by screen side, not by anatomy → if each hand is on the opposite wrist they're swapped;
  if a hand is on the other fist or the model didn't see it (mean confidence < 0.25) it's moved to its wrist; stray fingers → confidence 0.
- Self-check: fails if any body or foot point stays below 0.25.
- 2D warnings (they don't correct; printed for the original and the corrected): a rigid distance (upper arm, forearm,
  thigh, shin, torso, shoulder/hip width) that exceeds 1.3× its p75 over the animation: foreshortening only shortens, so
  a "long" bone is a misplaced point or mixed-up L/R. (There's no check for jumps between frames: sprites
  skip in-betweens and it gave false positives.)

## L/R criteria

SDPose flips the sides when the character turns. To decide:
- Front view (the face is visible): R on the **left** of the screen.
- Back view: R on the **right** of the screen.
- Profile: by continuity with neighboring frames; in sprites the far side is usually more shaded.
- Each leg comes out of its own hip; a limb that plays a role (kicking leg, punching arm) keeps its side for the whole animation.
- Verify by colors in `fixed_NN.png`: R leg green, L leg blue, R arm orange/yellow, L arm lime green.

## Notes

- Sprites reuse drawings (e.g. the tatsu spin): measure once and carry over with the vertical offset between identical frames.
- ComfyUI caches: re-extracting the same animation doesn't write a new JSON; `extract_pose.py` takes the newest `<name>_*.json`.
- `fix_pose.py` uses the workflow's `SaveImage`, so it also leaves PNGs in `<COMFY_OUTPUT_DIR>/<COMFY_SUBFOLDER>/<name>_fixed_*`.
- Use these scripts instead of one-liners or ad hoc scripts for the steps they already cover. No unnecessary `sleep`.
- Tests in `scripts/tests/`.
- Processed moves: `Ryu-shoryukens` (17 frames), `Ryu-hadoken` (13), `Ryu-tatsu` (27).
