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
    "parakeet": (
        "import torch, nemo.collections.asr as nemo_asr; from numba import cuda; "
        "assert (not torch.cuda.is_available()) or cuda.is_available(), 'numba CUDA target is unavailable'; "
        "print('parakeet env ok, numba cuda:', cuda.is_available())"
    ),
}


def setup_sasr_env(profile: str, root: Path = Path("/content/vcsasr-envs")) -> Path:
    directory = root / f"sasr-{profile}"
    python = directory / "bin" / "python"
    if not python.is_file():
        venv.EnvBuilder(with_pip=False, system_site_packages=True).create(directory)
    ensure_pip(python)
    if subprocess.run([str(python), "-c", SASR_CHECKS[profile]], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0:
        return python
    subprocess.run([str(python), "-m", "pip", "install", "--upgrade", "pip"], check=True)
    subprocess.run([str(python), "-m", "pip", "install", *SASR_PROFILES[profile]], check=True)
    subprocess.run([str(python), "-c", SASR_CHECKS[profile]], check=True)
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
