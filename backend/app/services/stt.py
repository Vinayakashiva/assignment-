"""Speech-to-Text service wrapping faster-whisper, Silero VAD, and Indic transliteration."""

import ctypes
import logging
import math
import re
import sys
import threading
from dataclasses import dataclass
from functools import lru_cache
from typing import List, Optional

import ctranslate2
import numpy as np
from faster_whisper import WhisperModel
from faster_whisper.vad import VadOptions, get_speech_timestamps
from indic_transliteration import sanscript

from app.config import Settings, get_settings

logger = logging.getLogger(__name__)

_DEVANAGARI_SPAN_RE = re.compile(r"[\u0900-\u097F]+")


@dataclass
class TranscriptionResult:
    """Structured result returned by STTService.transcribe_audio."""

    text: str
    language: str
    confidence: Optional[float]
    duration_seconds: float


def transliterate_devanagari_to_roman(text: str) -> str:
    """Transliterate Devanagari spans to Latin (ITRANS) while leaving English words intact."""
    if not text or not _DEVANAGARI_SPAN_RE.search(text):
        return text

    def _convert(match: re.Match[str]) -> str:
        dev_word = match.group(0)
        return sanscript.transliterate(dev_word, sanscript.DEVANAGARI, sanscript.ITRANS)

    return _DEVANAGARI_SPAN_RE.sub(_convert, text)


class STTService:
    """Thread-safe wrapper around a singleton faster-whisper WhisperModel."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._model: Optional[WhisperModel] = None
        self._active_device: Optional[str] = None
        self._load_lock = threading.Lock()
        self._infer_lock = threading.Lock()

    @staticmethod
    def _cuda_runtime_available() -> bool:
        """Verify both a CUDA GPU and required CUDA 12 runtime libraries are loadable."""
        try:
            if ctranslate2.get_cuda_device_count() <= 0:
                return False
            if sys.platform == "win32":
                ctypes.WinDLL("cublas64_12.dll")
            elif sys.platform.startswith("linux"):
                ctypes.CDLL("libcublas.so.12")
            return True
        except Exception:
            return False

    def _resolve_device_and_compute(self) -> tuple[str, str]:
        device = self.settings.WHISPER_DEVICE.lower().strip()
        if device == "auto":
            device = "cuda" if self._cuda_runtime_available() else "cpu"

        compute_type = self.settings.WHISPER_COMPUTE_TYPE.lower().strip()
        if compute_type == "auto":
            compute_type = "float16" if device == "cuda" else "int8"

        return device, compute_type

    def load_model(self, force_cpu: bool = False) -> WhisperModel:
        """Load the WhisperModel once (idempotent, thread-safe)."""
        if self._model is not None and not force_cpu:
            return self._model

        with self._load_lock:
            if self._model is None or force_cpu:
                if force_cpu:
                    device, compute_type = "cpu", "int8"
                else:
                    device, compute_type = self._resolve_device_and_compute()
                logger.info(
                    "Loading faster-whisper model size=%s device=%s compute_type=%s",
                    self.settings.WHISPER_MODEL_SIZE,
                    device,
                    compute_type,
                )
                self._model = WhisperModel(
                    self.settings.WHISPER_MODEL_SIZE,
                    device=device,
                    compute_type=compute_type,
                )
                self._active_device = device
                logger.info("faster-whisper model loaded successfully on %s", device)
        return self._model

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def detect_speech_segments(
        self,
        audio: np.ndarray,
        min_silence_duration_ms: Optional[int] = None,
    ) -> List[dict]:
        """Run faster-whisper's bundled Silero VAD to find speech timestamps in 16kHz audio."""
        if len(audio) == 0:
            return []

        silence_ms = (
            min_silence_duration_ms
            if min_silence_duration_ms is not None
            else self.settings.VAD_SILENCE_MS
        )
        vad_options = VadOptions(
            threshold=0.45,
            min_speech_duration_ms=250,
            min_silence_duration_ms=silence_ms,
            speech_pad_ms=200,
        )
        return get_speech_timestamps(
            audio,
            vad_options=vad_options,
            sampling_rate=self.settings.SAMPLE_RATE,
        )

    def _run_transcribe(
        self,
        model: WhisperModel,
        audio: np.ndarray,
        normalized_lang: Optional[str],
        effective_beam: int,
    ):
        """Execute faster-whisper transcription with VAD and Hinglish initial prompt."""
        segments_iter, info = model.transcribe(
            audio,
            language=normalized_lang,
            task="transcribe",
            beam_size=effective_beam,
            vad_filter=True,
            vad_parameters={
                "threshold": 0.45,
                "min_speech_duration_ms": 250,
                "min_silence_duration_ms": self.settings.VAD_SILENCE_MS,
                "speech_pad_ms": 200,
            },
            initial_prompt=self.settings.WHISPER_INITIAL_PROMPT,
            condition_on_previous_text=False,
        )
        return list(segments_iter), info

    def transcribe_audio(
        self,
        audio: np.ndarray,
        language: Optional[str] = None,
        beam_size: Optional[int] = None,
        romanize: bool = False,
    ) -> TranscriptionResult:
        """Transcribe a 16kHz mono float32 audio buffer using faster-whisper."""
        model = self.load_model()
        duration_seconds = round(len(audio) / float(self.settings.SAMPLE_RATE), 3)

        normalized_lang: Optional[str] = None
        if language and language.lower().strip() not in ("auto", ""):
            normalized_lang = language.lower().strip()

        effective_beam = beam_size if beam_size is not None else self.settings.WHISPER_BEAM_SIZE

        with self._infer_lock:
            try:
                segments, info = self._run_transcribe(
                    model, audio, normalized_lang, effective_beam
                )
            except RuntimeError as exc:
                err_msg = str(exc).lower()
                if (
                    self.settings.WHISPER_DEVICE.lower().strip() == "auto"
                    and self._active_device == "cuda"
                    and any(tok in err_msg for tok in ("cublas", "cudnn", "cuda"))
                ):
                    logger.warning(
                        "CUDA runtime error (%s); falling back to CPU int8", exc
                    )
                    model = self.load_model(force_cpu=True)
                    segments, info = self._run_transcribe(
                        model, audio, normalized_lang, effective_beam
                    )
                else:
                    raise

        texts: List[str] = []
        logprobs: List[float] = []
        for seg in segments:
            seg_text = seg.text.strip()
            if not seg_text:
                continue
            # Filter out high no-speech hallucinations if Whisper produces any
            if getattr(seg, "no_speech_prob", 0.0) > 0.85 and len(seg_text) < 20:
                continue
            texts.append(seg_text)
            if getattr(seg, "avg_logprob", None) is not None:
                logprobs.append(float(seg.avg_logprob))

        combined_text = " ".join(texts).strip()
        if romanize and combined_text:
            combined_text = transliterate_devanagari_to_roman(combined_text)

        confidence: Optional[float] = None
        if logprobs:
            mean_logprob = sum(logprobs) / len(logprobs)
            confidence = round(min(1.0, max(0.0, math.exp(mean_logprob))), 3)

        detected_language = (
            getattr(info, "language", None)
            or normalized_lang
            or "unknown"
        )

        return TranscriptionResult(
            text=combined_text,
            language=detected_language,
            confidence=confidence,
            duration_seconds=duration_seconds,
        )


@lru_cache
def get_stt_service() -> STTService:
    """Return the process-wide singleton STTService."""
    return STTService(get_settings())
