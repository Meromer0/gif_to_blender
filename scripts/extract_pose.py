"""Extracts poses from an animation (.webp / .gif) with SDPose in ComfyUI.

Usage:  python scripts/extract_pose.py refs/Ryu-hadoken.webp
Output: <POSES_DIR>/<name>.json
        <TEMP_DIR>/<name>/<name>_original.json   (uncorrected copy, used by fix_pose.py)
        <TEMP_DIR>/<name>/frame_NN.png            (detected pose)
        <TEMP_DIR>/<name>/src_NN.png              (original frame, same size as the JSON)
Configuration: .env in the project root.
"""
import json, shutil, sys, time, uuid
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent.parent  # project root (where .env lives)


def load_env(path):
    """Reads KEY=value lines; skips blank lines and comments (#)."""
    env = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            key, _, value = line.partition("=")
            env[key.strip()] = value.strip()
    return env


ENV = load_env(ROOT / ".env")


def cfg_path(key):
    """Path from .env; relative paths are resolved from the project root."""
    p = Path(ENV[key])
    return p if p.is_absolute() else ROOT / p


def api(path, data=None, headers=None):
    with urlopen(Request(ENV["COMFY_URL"] + path, data=data, headers=headers or {}), timeout=60) as r:
        return r.read()


def upload(path):
    b = uuid.uuid4().hex
    body = (f'--{b}\r\nContent-Disposition: form-data; name="image"; filename="{path.name}"\r\n'
            "Content-Type: application/octet-stream\r\n\r\n").encode() + path.read_bytes() + (
            f'\r\n--{b}\r\nContent-Disposition: form-data; name="overwrite"\r\n\r\ntrue\r\n--{b}--\r\n').encode()
    api("/upload/image", body, {"Content-Type": f"multipart/form-data; boundary={b}"})


def run(workflow, timeout=600):
    """Queues the workflow, waits for it to finish and returns its outputs."""
    pid = json.loads(api("/prompt", json.dumps({"prompt": workflow}).encode(),
                         {"Content-Type": "application/json"}))["prompt_id"]
    end = time.time() + timeout
    while time.time() < end:
        h = json.loads(api(f"/history/{pid}"))  # empty until the job finishes
        if h:
            status = h[pid]["status"]
            if status.get("status_str") != "success":
                sys.exit(f"ComfyUI failed: {json.dumps(status)[:2000]}")
            return h[pid]["outputs"]
        time.sleep(1)
    sys.exit(f"ComfyUI did not finish in {timeout}s (prompt {pid})")


def download(images, dest, stem):
    """Downloads an output's images as <stem>_NN.png, deleting those from a previous run."""
    for old in dest.glob(f"{stem}_*.png"):
        old.unlink()
    for i, img in enumerate(images, 1):
        q = urlencode({k: img[k] for k in ("filename", "subfolder", "type")})
        (dest / f"{stem}_{i:02d}.png").write_bytes(api(f"/view?{q}"))
    return len(images)


def node(wf, class_type):
    return next(k for k, v in wf.items() if v["class_type"] == class_type)


def main(anim):
    anim = Path(anim).resolve()
    name = anim.stem
    tmp = cfg_path("TEMP_DIR") / name
    tmp.mkdir(parents=True, exist_ok=True)

    upload(anim)
    wf = json.loads(cfg_path("WORKFLOW_EXTRACT").read_text(encoding="utf-8"))
    wf[node(wf, "LoadImage")]["inputs"]["image"] = anim.name
    wf[node(wf, "SavePoseKpsAsJsonFile")]["inputs"]["filename_prefix"] = f"{ENV['COMFY_SUBFOLDER']}/{name}"
    pose_preview = node(wf, "PreviewImage")
    # extra preview with the resized frames: same coordinates as the JSON
    wf["src"] = {"class_type": "PreviewImage", "inputs": {"images": [node(wf, "ResizeImageMaskNode"), 0]}}
    outputs = run(wf)

    n = download(outputs[pose_preview]["images"], tmp, "frame")
    download(outputs["src"]["images"], tmp, "src")

    # the node doesn't report the file; if ComfyUI used its cache it writes no new one -> take the newest
    comfy_dir = cfg_path("COMFY_OUTPUT_DIR") / ENV["COMFY_SUBFOLDER"]
    saved = sorted(comfy_dir.glob(f"{name}_*.json"), key=lambda p: p.stat().st_mtime)
    if not saved:
        sys.exit(f"Could not find {comfy_dir / (name + '_*.json')}")
    out = cfg_path("POSES_DIR") / f"{name}.json"
    shutil.copyfile(saved[-1], tmp / f"{name}_original.json")
    shutil.copyfile(saved[-1], out)
    print(f"{name}: {n} frames -> {out.relative_to(ROOT).as_posix()}, {tmp.relative_to(ROOT).as_posix()}/ "
          f"(frame_NN, src_NN, {name}_original.json)")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
