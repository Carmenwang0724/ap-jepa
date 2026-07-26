#!/usr/bin/env python3
"""Preflight check for the AP-JEPA GPU box.

Run this after installing the environment and before launching anything real:

    python scripts/preflight.py

Every check is independent and non fatal: the script always runs to the end and
prints a summary, so one broken thing does not hide the others. Exit code is 0
only if no check is marked FAIL.

"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import textwrap

RESULTS: list[tuple[str, str, str]] = []  # (status, name, detail)
PASS, WARN, FAIL = "PASS", "WARN", "FAIL"


def record(status: str, name: str, detail: str = "") -> None:
    RESULTS.append((status, name, detail))
    colour = {PASS: "\033[32m", WARN: "\033[33m", FAIL: "\033[31m"}.get(status, "")
    reset = "\033[0m" if colour else ""
    print(f"  {colour}[{status}]{reset} {name}")
    if detail:
        print(textwrap.indent(detail.rstrip(), "         "))


def sh(cmd: list[str]) -> str | None:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        return out.stdout.strip() if out.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def section(title: str) -> None:
    print(f"\n{title}\n" + "-" * len(title))


# --------------------------------------------------------------- host ----
def check_host() -> None:
    section("Host")

    v = sys.version_info
    record(
        PASS if v >= (3, 9) else FAIL,
        f"python {v.major}.{v.minor}.{v.micro}",
        "" if v >= (3, 9) else "need python >= 3.9",
    )

    cores = os.cpu_count() or 0
    detail = ""
    if cores < 8:
        detail = ("prerender.py renders frames one at a time on CPU. With few cores the\n"
                  "20k to 200k render calls per condition will dominate wall clock.")
    record(PASS if cores >= 8 else WARN, f"cpu cores: {cores}", detail)

    try:
        pages = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        gib = pages / 1024 ** 3
        record(PASS if gib >= 32 else WARN, f"host RAM: {gib:.0f} GiB")
    except (ValueError, OSError, AttributeError):
        record(WARN, "host RAM: could not determine")

    total, _, free = shutil.disk_usage(".")
    free_gib = free / 1024 ** 3
    detail = ""
    if free_gib < 60:
        detail = ("each 100k-pair prerendered condition is about 2.5 GB; the full\n"
                  "Cell-I/II/III set needs roughly 20 to 40 GB plus checkpoints.")
    record(
        PASS if free_gib >= 60 else WARN,
        f"free disk here: {free_gib:.0f} GiB of {total / 1024 ** 3:.0f} GiB",
        detail,
    )

    cwd = os.path.realpath(".")
    if any(cwd.startswith(p) for p in ("/home", "/nfs", "/mnt/nfs")):
        record(WARN, f"working dir: {cwd}",
               "this may be network storage. Ask about a local /scratch path:\n"
               "data loading from NFS can be an order of magnitude slower.")
    else:
        record(PASS, f"working dir: {cwd}")


# ---------------------------------------------------------------- gpu ----
def check_gpu() -> None:
    section("GPU")

    smi = sh(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.used,utilization.gpu",
              "--format=csv,noheader"])
    if smi is None:
        record(FAIL, "nvidia-smi", "not found or failed. Is this actually a GPU node?")
    else:
        record(PASS, f"nvidia-smi sees {len(smi.splitlines())} gpu(s)", smi)

    procs = sh(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory",
                "--format=csv,noheader"])
    if procs:
        record(WARN, "other processes are already using GPUs", procs +
               "\nCheck whose they are. Do not schedule onto a card someone else is on,\n"
               "and never kill another user's PID.")
    elif procs == "":
        record(PASS, "no compute processes currently on any GPU")

    try:
        import torch
    except ImportError:
        record(FAIL, "import torch", "pip install torch, see requirements.txt for the CUDA index url")
        return

    record(PASS, f"torch {torch.__version__} (built for CUDA {torch.version.cuda})")

    if not torch.cuda.is_available():
        record(FAIL, "torch.cuda.is_available()",
               "torch cannot see the GPUs. Almost always a CPU-only wheel or a\n"
               "CUDA version mismatch against the driver. Reinstall torch from the\n"
               "index url matching the CUDA version in the nvidia-smi header.")
        return

    n = torch.cuda.device_count()
    record(PASS if n >= 1 else FAIL, f"torch.cuda.device_count() = {n}")

    lines = []
    for i in range(n):
        props = torch.cuda.get_device_properties(i)
        lines.append(f"gpu {i}: {props.name}  {props.total_memory / 1024 ** 3:.0f} GiB  "
                     f"sm_{props.major}{props.minor}")
    if lines:
        record(PASS, "device properties", "\n".join(lines))

    if n and torch.cuda.get_device_properties(0).major >= 8:
        record(PASS, "TF32 available (sm_80+)",
               "set torch.backends.cuda.matmul.allow_tf32 = True and\n"
               "torch.backends.cudnn.allow_tf32 = True for free speedup.")

    # actually move data and compute, so a broken driver shows up here not mid-sweep
    try:
        x = torch.randn(2048, 2048, device="cuda")
        y = (x @ x).sum().item()
        assert y == y  # not NaN
        free_b, total_b = torch.cuda.mem_get_info()
        record(PASS, "cuda matmul smoke test",
               f"gpu0 free {free_b / 1024 ** 3:.1f} GiB of {total_b / 1024 ** 3:.1f} GiB")
        del x
        torch.cuda.empty_cache()
    except Exception as exc:  # noqa: BLE001
        record(FAIL, "cuda matmul smoke test", repr(exc))

    # the whole prerendered dataset should fit in VRAM
    try:
        _, total_b = torch.cuda.mem_get_info()
        need = 100_000 * 2 * 3 * 64 * 64  # uint8 bytes for a 100k-pair condition
        if total_b > need * 4:
            record(PASS, "dataset fits in VRAM",
                   f"a 100k-pair condition is {need / 1024 ** 3:.2f} GiB as uint8.\n"
                   "Load it to the GPU once and drop the DataLoader entirely.")
        else:
            record(WARN, "dataset may not fit comfortably in VRAM",
                   "use np.load(..., mmap_mode='r') so concurrent runs share page cache.")
    except Exception:  # noqa: BLE001
        pass


# ------------------------------------------------------------ rendering ----
def check_rendering() -> None:
    section("Headless rendering (MuJoCo / dm_control)")

    backend = os.environ.get("MUJOCO_GL")
    if backend is None:
        os.environ["MUJOCO_GL"] = "egl"
        record(WARN, "MUJOCO_GL was unset, defaulting to egl for this check",
               "export MUJOCO_GL=egl in your shell profile on a headless Linux node.")
    elif backend == "glfw" and sys.platform.startswith("linux"):
        record(FAIL, f"MUJOCO_GL={backend} on Linux",
               "glfw needs a display. Use egl on a headless node (or osmesa as a\n"
               "CPU-only fallback). Note prerender.py currently hardcodes glfw.")
    else:
        record(PASS, f"MUJOCO_GL={backend}")

    try:
        import mujoco  # noqa: F401
    except ImportError:
        record(FAIL, "import mujoco", "pip install mujoco")
        return

    try:
        from dm_control import suite
    except ImportError:
        record(FAIL, "import dm_control", "pip install dm_control")
        return

    for domain, task in (("reacher", "hard"), ("cheetah", "run")):
        try:
            env = suite.load(domain, task)
            frame = env.physics.render(64, 64, camera_id=0)
            flat = frame.std() < 1e-6
            record(
                WARN if flat else PASS,
                f"render {domain}-{task}: {frame.shape} {frame.dtype}",
                "frame is uniform. Rendering ran but produced a blank image; save a\n"
                "PNG and look at it before trusting any pixel result." if flat else "",
            )
        except Exception as exc:  # noqa: BLE001
            record(FAIL, f"render {domain}-{task}", repr(exc) +
                   "\nTry MUJOCO_GL=egl with MUJOCO_EGL_DEVICE_ID=0, then MUJOCO_GL=osmesa.")


# ----------------------------------------------------------- packages ----
def check_packages() -> None:
    section("Packages")
    required = ["numpy", "scipy", "sklearn", "matplotlib", "pandas", "yaml", "tqdm", "h5py"]
    missing = []
    for mod in required:
        try:
            __import__(mod)
        except ImportError:
            missing.append(mod)
    if missing:
        record(FAIL, "missing packages", ", ".join(missing) + "\npip install -r requirements.txt")
    else:
        record(PASS, "all required packages import")


def main() -> int:
    print("AP-JEPA preflight")
    print("=" * 60)
    check_host()
    check_gpu()
    check_rendering()
    check_packages()

    section("Summary")
    counts = {PASS: 0, WARN: 0, FAIL: 0}
    for status, _, _ in RESULTS:
        counts[status] = counts.get(status, 0) + 1
    print(f"  {counts[PASS]} pass, {counts[WARN]} warn, {counts[FAIL]} fail")

    if counts[FAIL]:
        print("\n  Failures:")
        for status, name, _ in RESULTS:
            if status == FAIL:
                print(f"    - {name}")
        print("\n  Do not launch the sweep until these are resolved.")
        print("  Resolve these before launching the sweep.")
        return 1

    print("\n  Clear for the smoke test .")
    print("  Do not skip the smoke test.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
