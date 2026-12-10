#!/usr/bin/env python3
"""Create isolated Colab virtual environments for the 3 SASR backbones without touching base dependencies.

Note on Cohere Transcribe 2 Nano (from official Hugging Face model card):
``CohereLabs/cohere-transcribe-2.0-nano`` uses ``cohere_asr_v2`` in recent Hugging Face ``transformers``, so the
``cohere`` profile installs ``transformers`` directly from ``huggingface/transformers`` git ``main``.
"""

from __future__ import annotations

import argparse
import subprocess
import venv
from pathlib import Path

from setup_asr_env import ensure_pip

SASR_PROFILES: dict[str, list[str]] = {
    "cohere": [
        "git+https://github.com/huggingface/transformers.git",
        "accelerate",
        "sentencepiece",
        "librosa",
        "soundfile==0.13.1",
    ],
    "moonshine": ["transformers>=4.49.0", "accelerate", "tokenizers", "soundfile==0.13.1"],
    # NeMo 3 lists numba for macOS only: on Linux the CUDA target that the TDT loss needs comes from the ``cu12`` extra
    # (``numba-cuda[cu12]``), and the CUDA-graph decoder asks for cuda-python >= 12.6 (nemo/core/utils/optional_libs.py).
    "parakeet": ["nemo_toolkit[asr,cu12]>=2.1.0", "numba-cuda[cu12]", "cuda-python>=12.6,<13", "soundfile==0.13.1"],
}

SASR_CHECKS: dict[str, str] = {
    "cohere": (
        "import transformers; from transformers import CohereAsrV2ForConditionalGeneration, AutoProcessor; "
        "print('cohere env ok:', transformers.__version__)"
    ),
    "moonshine": "from transformers import MoonshineForConditionalGeneration; print('moonshine env ok')",
    # The TDT loss raises without numba's CUDA target, so a GPU runtime must see it; a CPU runtime only needs the import.
    # Only the NeMo import decides whether the env is usable.  numba's CUDA target is reported, not asserted: when it is
    # missing, the 0-step check stops at the TDT loss with NeMo's own message, which names the cause.
    "parakeet": (
        "import torch, nemo, nemo.collections.asr as nemo_asr\n"
        "print('parakeet env ok: nemo', nemo.__version__, '| torch', torch.__version__, '| torch CUDA', torch.version.cuda)\n"
        "try:\n"
        "    from numba import cuda\n"
        "    print('numba cuda.is_available():', cuda.is_available())\n"
        "except Exception as exc:\n"
        "    print('numba CUDA target could not be loaded:', type(exc).__name__, exc)\n"
    ),
}


def _cuda_major() -> str:
    """CUDA major version of the runtime's torch build ("12" or "13"); the numba-cuda wheels must match it."""
    try:
        import torch

        major = (torch.version.cuda or "").split(".")[0]
    except Exception:  # noqa: BLE001
        major = ""
    return major if major in ("12", "13") else "12"


def profile_requirements(profile: str) -> list[str]:
    """Packages of one profile, with the Parakeet CUDA extras matched to the runtime's CUDA major version."""
    reqs = list(SASR_PROFILES[profile])
    major = _cuda_major()
    if profile == "parakeet" and major != "12":
        nxt = str(int(major) + 1)
        reqs = [r.replace("cu12", f"cu{major}").replace("cuda-python>=12.6,<13", f"cuda-python>={major},<{nxt}") for r in reqs]
    return reqs


def _run_check(python: Path, profile: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([str(python), "-c", SASR_CHECKS[profile]], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


def setup_sasr_env(profile: str, root: Path = Path("/content/vcsasr-envs")) -> Path:
    directory = root / f"sasr-{profile}"
    python = directory / "bin" / "python"
    if not python.is_file():
        venv.EnvBuilder(with_pip=False, system_site_packages=True).create(directory)
    ensure_pip(python)
    first = _run_check(python, profile)
    if first.returncode == 0:
        print(first.stdout.strip(), flush=True)
        return python
    # A notebook does not show a child process's output, so everything below is captured and printed here.
    reqs = profile_requirements(profile)
    print(f"[env:{profile}] pip install {' '.join(reqs)}", flush=True)
    for cmd in ([str(python), "-m", "pip", "install", "--upgrade", "pip"], [str(python), "-m", "pip", "install", *reqs]):
        done = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if done.returncode != 0:
            raise RuntimeError(f"[env:{profile}] pip failed ({' '.join(cmd[2:])}):\n" + "\n".join(done.stdout.splitlines()[-40:]))
    check = _run_check(python, profile)
    print(check.stdout.strip(), flush=True)
    if check.returncode != 0:
        raise RuntimeError(f"[env:{profile}] the import check failed after installing {reqs}:\n" + "\n".join(check.stdout.splitlines()[-40:]))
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
