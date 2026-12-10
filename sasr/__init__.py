"""Multi-Backbone Spatial-Acoustic Speech Recognition (SASR).

Isolated package implementing:
- Variable-channel (M=1..4) spatial covariance, MVDR and T-F directional coherence maps (:mod:`sasr.physics`)
- Voice-and-space neural complex STFT separator producing both clean multi-track waveforms and 4-channel spatial Mel maps (:mod:`sasr.frontend`)
- Ground-truth early-reflection target rendering and overlap-focused separation losses (:mod:`sasr.render`, :mod:`sasr.loss`)
- Plug-and-play spatial adapters for Parakeet-TDT-0.6B, Cohere-Transcribe-2-Nano and Moonshine-Base in both ``turn`` and ``full`` modes (:mod:`sasr.backbones`)
- Multi-track speaker stem export and confidence-gated hybrid ASR routing (:mod:`sasr.stems`, :mod:`sasr.hybrid`)
"""

from sasr.config import BACKBONES, MODES, SasrConfig

__all__ = ["BACKBONES", "MODES", "SasrConfig"]
