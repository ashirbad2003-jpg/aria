"""
Real speech recognition front-end (replaces asr_sim for Paper 3).

This is the substitution the design paper promised: the feature vector,
the router and the calibration are unchanged, and only the source of the
three acoustic numbers moves from a simulation to a decoder. If the
routing argument is sound, nothing downstream should need editing.

Where the numbers come from
---------------------------
faster-whisper returns, per segment:
    avg_logprob      mean token log-probability over the segment
    no_speech_prob   probability the segment contains no speech
and, with word_timestamps=True, a probability per word. The minimum of
those, in log space, is min_logprob: the decoder's report on the single
word it was least sure of. That feature carried the most weight in the
simulated ablation, so it is the one to watch on real audio.

Scale note. The simulator produced avg_logprob roughly in [-1.4, -0.1].
Whisper's real avg_logprob typically sits in [-1.0, -0.05] for clean
close-talk speech and falls sharply under noise. The ranges overlap but
are not identical, which is exactly why the router must be re-calibrated
on recorded audio rather than reusing data/router_model.json. Running
calibrate.py against real trials is a required step, not an optional one.

Usage
-----
    from aria.asr_whisper import WhisperASR
    asr = WhisperASR(model_size="small.en")
    result = asr.transcribe("clip.wav")
    result.text                  # transcript
    result.confidence            # AcousticConfidence, simulated=False
    result.confidence.as_features()
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .asr_sim import AcousticConfidence

# Word probabilities of exactly 0 would give -inf; clamp first.
_MIN_PROB = 1e-4

# Model sizes worth trying, cheapest first. tiny.en is for smoke tests
# only: its error rate is high enough to distort the routing labels.
SUGGESTED_MODELS = ["base.en", "small.en", "medium.en", "large-v3"]


@dataclass
class Transcription:
    text: str
    confidence: AcousticConfidence
    duration_s: float
    n_words: int
    model: str
    # Per-word decoder output, in spoken order: {"w": word, "p": probability,
    # "t0": start s, "t1": end s}. Paper 3 needs it for argument-aligned
    # confidence and the sequence encoder; empty when nothing was decoded.
    words: List[Dict] = field(default_factory=list)

    def as_record(self) -> Dict:
        """The ASRResult of the architecture (L1), in cache-line form."""
        c = self.confidence
        return {"text": self.text, "words": self.words,
                "avg_lp": c.avg_logprob, "min_lp": c.min_logprob,
                "p_ns": c.no_speech_prob, "dur_s": round(self.duration_s, 3),
                "model": self.model}

    @property
    def speaking_rate(self) -> float:
        """Words per second. Not in the seven-feature vector yet.

        Worth testing as an eighth feature once real audio exists:
        unusually fast or slow speech correlates with recognition
        difficulty, and the simulation could not produce it. If it
        improves AUC it is a new finding for the journal paper.
        """
        return self.n_words / self.duration_s if self.duration_s > 0 else 0.0


class WhisperASR:
    """Thin wrapper that yields the same three acoustic features as the simulator."""

    def __init__(self, model_size: str = "small.en", device: str = "auto",
                 compute_type: str = "int8", download_root: Optional[str] = None,
                 cpu_threads: int = 0, device_index: int = 0):
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "faster-whisper is required for real ASR.\n"
                "    pip install faster-whisper\n"
                "On a machine with an NVIDIA GPU, pass device='cuda' and "
                "compute_type='float16' for roughly a tenfold speed-up."
            ) from exc

        if device == "auto":
            device = "cuda" if self._cuda_available() else "cpu"
        if device == "cpu" and compute_type == "float16":
            compute_type = "int8"

        self.model_size = model_size
        self.device = device
        # cpu_threads=0 keeps CTranslate2's default; the Phase 3 pass sets it
        # explicitly when several worker processes share the CPU.
        self._model = WhisperModel(model_size, device=device,
                                   compute_type=compute_type,
                                   download_root=download_root,
                                   cpu_threads=cpu_threads,
                                   device_index=device_index)

    @staticmethod
    def _cuda_available() -> bool:
        try:
            import ctranslate2
            return ctranslate2.get_cuda_device_count() > 0
        except Exception:
            return False

    def transcribe(self, audio_path, language: str = "en",
                   beam_size: int = 5) -> Transcription:
        """audio_path: a file path, or a 16 kHz mono float32 numpy array
        (used for the noise-mixed clips in the robustness experiment)."""
        if isinstance(audio_path, (str, os.PathLike)):
            audio_path = os.fspath(audio_path)
            if not os.path.exists(audio_path):
                raise FileNotFoundError(audio_path)

        segments, info = self._model.transcribe(
            audio_path,
            language=language,
            beam_size=beam_size,
            word_timestamps=True,       # needed for min_logprob
            vad_filter=False,           # keep silence; no_speech_prob is a feature
        )
        segments = list(segments)       # generator -> list, decoding happens here

        if not segments:
            # Nothing decoded. Report maximum uncertainty rather than
            # raising: a silent or unintelligible clip is a routing case,
            # not an error, and Tier A should never see it.
            return Transcription(
                text="",
                confidence=AcousticConfidence(
                    avg_logprob=-3.0, min_logprob=-3.0, no_speech_prob=1.0,
                    condition="recorded", simulated=False),
                duration_s=float(getattr(info, "duration", 0.0)),
                n_words=0, model=self.model_size)

        text = " ".join(s.text.strip() for s in segments).strip()

        # Duration-weighted mean, so a long segment is not outvoted by a short one.
        total = sum(max(s.end - s.start, 1e-3) for s in segments)
        avg_logprob = sum(s.avg_logprob * max(s.end - s.start, 1e-3)
                          for s in segments) / total

        # Worst single word across the whole utterance.
        word_probs: List[float] = [
            max(w.probability, _MIN_PROB)
            for s in segments for w in (s.words or [])
            if w.probability is not None
        ]
        if word_probs:
            min_logprob = math.log(min(word_probs))
        else:
            # No word timestamps came back; fall back to the worst segment
            # mean, and offset so the feature keeps its usual relation to
            # avg_logprob rather than collapsing onto it.
            min_logprob = min(s.avg_logprob for s in segments) - 0.30

        no_speech_prob = max(s.no_speech_prob for s in segments)

        words = [{"w": w.word.strip(),
                  "p": round(float(w.probability), 6),
                  "t0": round(float(w.start), 3),
                  "t1": round(float(w.end), 3)}
                 for s in segments for w in (s.words or [])
                 if w.probability is not None]

        return Transcription(
            text=text,
            confidence=AcousticConfidence(
                avg_logprob=round(float(avg_logprob), 4),
                min_logprob=round(float(min_logprob), 4),
                no_speech_prob=round(float(no_speech_prob), 4),
                condition="recorded",
                simulated=False),
            duration_s=float(getattr(info, "duration", total)),
            n_words=len(text.split()),
            model=self.model_size,
            words=words)


# Speech gate (L1): below this point the clip goes back to the user as
# "ask again" before any parsing or routing happens.
GATE_NO_SPEECH = 0.8


def speech_gate(t: Transcription) -> bool:
    """True if the clip may continue to the parser; False means 'ask again'
    (empty transcript, or the decoder thinks there is no speech)."""
    return bool(t.text.strip()) and t.confidence.no_speech_prob < GATE_NO_SPEECH


def self_test(audio_path: str, model_size: str = "base.en") -> None:
    """Run once on a recorded clip to confirm the features come through."""
    asr = WhisperASR(model_size=model_size)
    r = asr.transcribe(audio_path)
    print(f"model            {r.model} on {asr.device}")
    print(f"transcript       {r.text!r}")
    print(f"duration         {r.duration_s:.2f} s, {r.n_words} words, "
          f"{r.speaking_rate:.2f} w/s")
    f = r.confidence.as_features()
    print(f"avg_logprob      {f['avg_logprob']:+.4f}")
    print(f"min_logprob      {f['min_logprob']:+.4f}")
    print(f"no_speech_prob   {f['no_speech_prob']:.4f}")
    print(f"simulated        {r.confidence.simulated}")
    print(f"speech gate      {'pass' if speech_gate(r) else 'ask again'}")
    print(f"words            {len(r.words)}")
    for w in r.words:
        print(f"    {w['t0']:6.2f}-{w['t1']:6.2f}  p={w['p']:.4f}  "
              f"log p={math.log(max(w['p'], _MIN_PROB)):+.3f}  {w['w']}")
    if f["min_logprob"] >= f["avg_logprob"]:
        print("\nWARNING: min_logprob is not below avg_logprob. Word "
              "timestamps probably did not come back; check the "
              "faster-whisper version before collecting a corpus.")


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print(__doc__)
        print("usage: python -m aria.asr_whisper <clip.wav> [model_size]")
        raise SystemExit(1)
    self_test(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "base.en")
