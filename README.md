# gif_to_blender

A pipeline that turns 2D sprite animations (`.webp` / `.gif`) into skeletal animation in Blender.

> **This is an AI-built project.** The code was written with Claude Code (Anthropic), and pose
> detection is done by an existing AI model (SDPose). Nothing here is a new model or a new tool:
> it is glue code that chains existing tools together. All the heavy lifting belongs to them.

## Why

The goal is to take 2D motion from a GIF, a video or a sprite animation and get a usable, editable 3D
animation out of it: keyframes on a real rig that you can tweak, retarget and reuse, not a baked mesh.

The hard part is that a 2D frame has no depth. Every limb can be pointing toward the camera or away from it,
sprites swap or hide sides as the character turns, and the drawing is often stylized rather than anatomical.
The pipeline recovers the missing dimension with what it does know:

- **Bone lengths**: a bone that looks shorter than it really is must be tilted in depth.
- **Human limits**: joint range of motion, elbows and knees that only bend one way, and limbs that can't pass through the body.
- **Balance and continuity**: the feet stay under the body, and poses don't jump between frames.
- **Manual corrections**: where the data is ambiguous, fixes are stored per frame as data instead of being hard-coded.

Right now the input is `.webp` / `.gif` sprite animations. Video is the next target: the same steps apply once it is split into frames.

## Tools it relies on

| Tool | Role |
|---|---|
| [ComfyUI](https://github.com/comfyanonymous/ComfyUI) | Runs the pose-detection workflows (via its HTTP API) |
| SDPose (`sdpose_wholebody_fp16.safetensors`) + its ComfyUI nodes | Detects OpenPose keypoints (body, hands, feet) per frame |
| [Blender](https://www.blender.org/) | Rigging and animation target |
| [Blender MCP](https://projects.blender.org/lab/blender_mcp) | Lets Claude Code drive Blender |
| [Claude Code](https://claude.com/claude-code) | Wrote the scripts and does the per-frame review and corrections |

## Pipeline

1. **Extract**: `python scripts/extract_pose.py refs/<name>.webp`. Sends the frames to ComfyUI and saves the raw OpenPose JSON.
2. **Review and correct**: compare the detected poses with the source frames and write fixes (moved points, swapped left/right sides) into `temp/corrections.json`.
3. **Apply**: `python scripts/fix_pose.py refs/<name>.webp`. Applies the corrections, writes `poses/<name>.json` and redraws the frames to check them.
4. **To 3D**: run `scripts/pose_to_blender.py` inside Blender. It lifts the 2D keypoints to 3D (depth from bone lengths, plus human range-of-motion and collision costs) and creates an action on the armature.

The full process, the correction format and the 3D details are in [CLAUDE.md](CLAUDE.md). It is written in Spanish, and it doubles as the instructions Claude Code follows.

## Setup

- Python 3 (standard library only; `pose_to_blender.py` uses Blender's bundled Python).
- ComfyUI running with the SDPose model and nodes installed.
- A `.env` file at the project root (not committed):

```ini
COMFY_URL=http://127.0.0.1:8000
COMFY_OUTPUT_DIR=<ComfyUI --output-directory>
COMFY_SUBFOLDER=Poses
POSES_DIR=poses
TEMP_DIR=temp
CORRECTIONS=temp/corrections.json
WORKFLOW_EXTRACT=utility_sdpose_ood_gif2pose.json
WORKFLOW_DRAW=utility_keypoint_to_pose.json
BLENDER_ARMATURE=root
RIG_PROFILE=scripts/rig_profile.json
```

Input sprites, extracted poses, the rig model and temp files are not included. Bring your own.
