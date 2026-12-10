#!/usr/bin/env python3
"""Create isolated Colab virtual environments for the 3 SASR backbones without touching base dependencies.

Note on Cohere Transcribe 2 Nano (from official Hugging Face model card):
``CohereLabs/cohere-transcribe-2.0-nano`` uses ``cohere_asr_v2`` in recent Hugging Face ``transformers``, so the
``cohere`` profile installs ``transformers`` directly from ``huggingface/transformers`` git ``main``.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import venv
from pathlib import Path

from setup_asr_env import ensure_pip

# numba-cuda still registers ``np.row_stack``, which newer NumPy no longer has; the TDT loss then dies while compiling
# its first CUDA kernel.  2.2 is the line this repository already pins (requirements.txt).
NUMPY_FOR_NUMBA = "numpy>=2.1,<2.3"

SASR_PROFILES: dict[str, list[str]] = {
    "cohere": [
        "git+https://github.com/huggingface/transformers.git",
        "accelerate",
        "sentencepiece",
        "librosa",
        "soundfile==0.13.1",
    ],
    "moonshine": ["transformers>=4.49.0", "accelerate", "tokenizers", "soundfile==0.13.1"],
    # NeMo pulls its own torch.  In a venv that also sees the base runtime's packages that torch met the runtime's
    # torchvision ("operator torchvision::nms does not exist") and then its NCCL ("undefined symbol: ncclCommResume"),
    # so this profile is built WITHOUT the base packages (ISOLATED_PROFILES) and lists everything sasr.train imports.
    # NeMo 3 lists numba for macOS only: on Linux the CUDA target that the TDT loss needs comes from ``numba-cuda``,
    # and the CUDA-graph decoder asks for cuda-python >= 12.6 (nemo/core/utils/optional_libs.py).  The two CUDA
    # packages are installed in a second step, matched to the CUDA major version of the venv's own torch.
    "parakeet": [
        "nemo_toolkit[asr]>=2.1.0", "torchvision", "torchaudio", "soundfile==0.13.1", NUMPY_FOR_NUMBA,
        "speechbrain==1.1.2", "scipy", "safetensors", "huggingface_hub",
        "pyroomacoustics @ git+https://github.com/LCAV/pyroomacoustics@v0.8.5",
        "numba-cuda[cu12]", "cuda-python>=12.6,<13",
    ],
}

# Profiles whose venv must not see the base runtime's site-packages.
ISOLATED_PROFILES = frozenset({"parakeet"})

SASR_CHECKS: dict[str, str] = {
    "cohere": (
        "import transformers; from transformers import CohereAsrV2ForConditionalGeneration, AutoProcessor; "
        "print('cohere env ok:', transformers.__version__)"
    ),
    "moonshine": "from transformers import MoonshineForConditionalGeneration; print('moonshine env ok')",
    # The TDT loss raises without numba's CUDA target, so a GPU runtime must see it; a CPU runtime only needs the import.
    # On a GPU runtime a one-line CUDA kernel is compiled and run, because that is what the TDT loss does on its first
    # step: an env where the imports work but numba cannot compile (NumPy too new, missing NVVM) must be rebuilt.
    "parakeet": (
        "import torch, nemo, nemo.collections.asr as nemo_asr\n"
        "import torchvision, torchaudio, speechbrain, pyroomacoustics, scipy, safetensors, soundfile\n"
        "print('parakeet env ok: nemo', nemo.__version__, '| torch', torch.__version__, '| torch CUDA', torch.version.cuda, "
        "'| GPU visible', torch.cuda.is_available(), '| torchvision', torchvision.__version__, '| torchaudio', torchaudio.__version__)\n"
        "if torch.cuda.is_available():\n"
        "    import numpy as np\n"
        "    from numba import cuda\n"
        "    @cuda.jit\n"
        "    def _one(a):\n"
        "        a[0] = 1.0\n"
        "    arr = cuda.to_device(np.zeros(1, dtype=np.float32))\n"
        "    _one[1, 1](arr)\n"
        "    assert arr.copy_to_host()[0] == 1.0\n"
        "    print('numba CUDA kernel compiled and ran | numpy', np.__version__)\n"
    ),
}


def _is_cuda_package(req: str) -> bool:
    return req.startswith(("numba-cuda", "cuda-python"))


def cuda_requirements(profile: str, cuda_major: str) -> list[str]:
    """The profile's CUDA-specific packages for one CUDA major version ("12" or "13"; anything else means 12).

    >>> cuda_requirements("parakeet", "13")
    ['numba-cuda[cu13]', 'cuda-python>=13,<14']
    >>> cuda_requirements("parakeet", "12")
    ['numba-cuda[cu12]', 'cuda-python>=12.6,<13']
    >>> cuda_requirements("moonshine", "13")
    []
    """
    reqs = [r for r in SASR_PROFILES[profile] if _is_cuda_package(r)]
    if cuda_major == "13":
        reqs = [r.replace("cu12", "cu13").replace("cuda-python>=12.6,<13", "cuda-python>=13,<14") for r in reqs]
    return reqs


def _venv_cuda_major(python: Path) -> str:
    done = subprocess.run([str(python), "-c", "import torch; print((torch.version.cuda or '').split('.')[0])"],
                          stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    return done.stdout.strip().splitlines()[-1] if done.returncode == 0 and done.stdout.strip() else ""


def _pip(python: Path, profile: str, args: list[str]) -> None:
    # The runtime's own pip installs into the venv (``pip --python``), so the venv needs no pip of its own.
    # A notebook does not show a child process's output, so it is captured and put into the error.
    print(f"[env:{profile}] pip {' '.join(args)}", flush=True)
    done = subprocess.run([sys.executable, "-m", "pip", "--python", str(python), *args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if done.returncode != 0:
        raise RuntimeError(f"[env:{profile}] pip failed ({' '.join(args)}):\n" + "\n".join(done.stdout.splitlines()[-40:]))


def _sees_base_packages(directory: Path) -> bool:
    try:
        cfg = (directory / "pyvenv.cfg").read_text(encoding="utf-8")
    except OSError:
        return False
    return any(line.replace(" ", "").lower() == "include-system-site-packages=true" for line in cfg.splitlines())


def _run_check(python: Path, profile: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([str(python), "-c", SASR_CHECKS[profile]], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


def setup_sasr_env(profile: str, root: Path = Path("/content/vcsasr-envs")) -> Path:
    directory = root / f"sasr-{profile}"
    python = directory / "bin" / "python"
    isolated = profile in ISOLATED_PROFILES
    if isolated and directory.exists() and _sees_base_packages(directory):
        print(f"[env:{profile}] removing a venv that shares the base runtime's packages", flush=True)
        shutil.rmtree(directory)
    if not python.is_file():
        venv.EnvBuilder(with_pip=False, system_site_packages=not isolated).create(directory)
    if not isolated:
        ensure_pip(python)
    first = _run_check(python, profile)
    if first.returncode == 0:
        print(first.stdout.strip(), flush=True)
        return python
    _pip(python, profile, ["install", *[r for r in SASR_PROFILES[profile] if not _is_cuda_package(r)]])
    cuda_reqs = cuda_requirements(profile, _venv_cuda_major(python))
    if cuda_reqs:
        # repeat the NumPy bound so this second step cannot move NumPy out of the range numba-cuda accepts
        _pip(python, profile, ["install", *cuda_reqs, *[r for r in SASR_PROFILES[profile] if r.startswith("numpy")]])
    check = _run_check(python, profile)
    print(check.stdout.strip(), flush=True)
    if check.returncode != 0:
        raise RuntimeError(f"[env:{profile}] the import check failed after installing {SASR_PROFILES[profile]}:\n" + "\n".join(check.stdout.splitlines()[-40:]))
    return python


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--profile", choices=SASR_PROFILES, required=True)
    parser.add_argument("--root", type=Path, default=Path("/content/vcsasr-envs"))
    args = parser.parse_args(argv)
    print(setup_sasr_env(args.profile, args.root), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
