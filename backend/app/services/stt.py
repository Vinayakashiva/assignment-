"""Speech-to-Text service supporting Groq Whisper API (Vercel) and local faster-whisper."""

from __future__ import annotations

import ctypes
import io
import logging
import math
import re
import sys
import threading
import wave
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Any, List, Optional

import httpx
from indic_transliteration import sanscript

from app.config import Settings, get_settings

if TYPE_CHECKING:
    import numpy as np
    from faster_whisper import WhisperModel

logger = logging.getLogger(__name__)

_DEVANAGARI_SPAN_RE = re.compile(r"[\u0900-\u097F]+")

_LANGUAGE_NAME_TO_CODE = {
    "english": "en",
    "hindi": "hi",
    "urdu": "ur",
    "punjabi": "pa",
    "bengali": "bn",
    "marathi": "mr",
    "gujarati": "gu",
    "tamil": "ta",
    "telugu": "te",
    "kannada": "kn",
    "malayalam": "ml",
    "spanish": "es",
    "french": "fr",
    "german": "de",
    "chinese": "zh",
    "japanese": "ja",
    "arabic": "ar",
}


@dataclass
class TranscriptionResult:
    """Structured result returned by STTService."""

    text: str
    language: str
    confidence: Optional[float]
    duration_seconds: float


def normalize_language_code(raw_language: Optional[str], fallback: Optional[str] = None) -> str:
    """Normalize Whisper/Groq language names or ISO codes to short lowercase codes."""
    candidate = (raw_language or fallback or "unknown").strip().lower()
    return _LANGUAGE_NAME_TO_CODE.get(candidate, candidate)


def transliterate_devanagari_to_roman(text: str) -> str:
    """Transliterate Devanagari spans to Latin (ITRANS) while leaving English words intact."""
    if not text or not _DEVANAGARI_SPAN_RE.search(text):
        return text

    def _convert(match: re.Match[str]) -> str:
        dev_word = match.group(0)
        return sanscript.transliterate(dev_word, sanscript.DEVANAGARI, sanscript.ITRANS)

    return _DEVANAGARI_SPAN_RE.sub(_convert, text)


def wav_duration_seconds(wav_bytes: bytes) -> float:
    """Compute audio duration from WAV headers without external dependencies."""
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate() or 16000
            return round(frames / float(rate), 3)
    except Exception:
        return 0.0


class STTService:
    """Thread-safe STT service supporting Groq Whisper HTTP API and local faster-whisper."""

    GROQ_TRANSCRIPTIONS_URL = "https://api.groq.com/openai/v1/audio/transcriptions"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._model: Optional[Any] = None
        self._active_device: Optional[str] = None
        self._load_lock = threading.Lock()
        self._infer_lock = threading.Lock()

    @staticmethod
    def _cuda_runtime_available() -> bool:
        """Verify both a CUDA GPU and required CUDA 12 runtime libraries are loadable."""
        try:
            import ctranslate2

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
        """Load local faster-whisper WhisperModel once (idempotent, thread-safe)."""
        if self._model is not None and not force_cpu:
            return self._model

        from faster_whisper import WhisperModel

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

        from faster_whisper.vad import VadOptions, get_speech_timestamps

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
        """Transcribe a 16kHz mono float32 audio buffer using local faster-whisper."""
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

        detected_language = normalize_language_code(
            getattr(info, "language", None),
            normalized_lang,
        )

        return TranscriptionResult(
            text=combined_text,
            language=detected_language,
            confidence=confidence,
            duration_seconds=duration_seconds,
        )

    def transcribe_wav_via_groq(
        self,
        wav_bytes: bytes,
        filename: str = "audio.wav",
        language: Optional[str] = None,
        romanize: bool = False,
    ) -> TranscriptionResult:
        """Transcribe a WAV audio chunk via Groq's Whisper API (~0.3s latency)."""
        api_key = self.settings.GROQ_API_KEY.strip()
        if not api_key:
            raise RuntimeError(
                "GROQ_API_KEY is not configured. Add GROQ_API_KEY in Vercel Environment Variables."
            )

        normalized_lang: Optional[str] = None
        if language and language.lower().strip() not in ("auto", ""):
            normalized_lang = language.lower().strip()

        form_data = {
            "model": self.settings.GROQ_WHISPER_MODEL,
            "prompt": self.settings.WHISPER_INITIAL_PROMPT,
            "response_format": "verbose_json",
            "temperature": "0",
        }
        if normalized_lang:
            form_data["language"] = normalized_lang

        with httpx.Client(timeout=30.0) as client:
            response = client.post(
                self.GROQ_TRANSCRIPTIONS_URL,
                headers={"Authorization": f"Bearer {api_key}"},
                data=form_data,
                files={"file": (filename, wav_bytes, "audio/wav")},
            )

        if response.status_code >= 400:
            detail = response.text[:300]
            raise RuntimeError(f"Groq STT API error ({response.status_code}): {detail}")

        payload = response.json()
        segments = payload.get("segments") or []

        texts: List[str] = []
        logprobs: List[float] = []
        for seg in segments:
            seg_text = str(seg.get("text") or "").strip()
            if not seg_text:
                continue
            no_speech_prob = float(seg.get("no_speech_prob") or 0.0)
            if no_speech_prob > 0.85 and len(seg_text) < 20:
                continue
            texts.append(seg_text)
            if seg.get("avg_logprob") is not None:
                logprobs.append(float(seg["avg_logprob"]))

        combined_text = " ".join(texts).strip() if texts else str(payload.get("text") or "").strip()
        # Avoid Whisper hallucinating prompt text on pure silence if segments were all filtered
        if segments and not texts:
            combined_text = ""

        if romanize and combined_text:
            combined_text = transliterate_devanagari_to_roman(combined_text)

        confidence: Optional[float] = None
        if logprobs:
            mean_logprob = sum(logprobs) / len(logprobs)
            confidence = round(min(1.0, max(0.0, math.exp(mean_logprob))), 3)

        duration = payload.get("duration")
        duration_seconds = (
            round(float(duration), 3)
            if duration is not None
            else wav_duration_seconds(wav_bytes)
        )
        detected_language = normalize_language_code(
            payload.get("language"),
            normalized_lang,
        )

        return TranscriptionResult(
            text=combined_text,
            language=detected_language,
            confidence=confidence,
            duration_seconds=duration_seconds,
        )

    def transcribe_wav_bytes(
        self,
        wav_bytes: bytes,
        filename: str = "audio.wav",
        language: Optional[str] = None,
        romanize: bool = False,
        beam_size: Optional[int] = None,
    ) -> TranscriptionResult:
        """Transcribe WAV bytes using Groq Whisper (when configured) or local faster-whisper."""
        if self.settings.effective_stt_provider == "groq":
            return self.transcribe_wav_via_groq(
                wav_bytes=wav_bytes,
                filename=filename,
                language=language,
                romanize=romanize,
            )

        import numpy as np

        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            frames = wf.readframes(wf.getnframes())
            pcm16 = np.frombuffer(frames, dtype=np.int16)
            audio = pcm16.astype(np.float32) / 32768.0

        return self.transcribe_audio(
            audio=audio,
            language=language,
            beam_size=beam_size,
            romanize=romanize,
        )


@lru_cache
def get_stt_service() -> STTService:
    """Return the process-wide singleton STTService."""
    return STTService(get_settings())
