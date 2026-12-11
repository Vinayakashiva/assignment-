import React, { useCallback, useEffect, useRef, useState } from "react";
import { getHealth, getWebSocketUrl, transcribeAudioChunk } from "../api.js";
import workletUrl from "../audio/worklet.js?url";

/**
 * Wrap an array of Int16Array 16 kHz mono PCM chunks into a standard WAV Blob.
 */
function encodePcm16Wav(chunks, sampleRate = 16000) {
  let totalSamples = 0;
  for (const chunk of chunks) {
    totalSamples += chunk.length;
  }

  const dataByteLength = totalSamples * 2;
  const buffer = new ArrayBuffer(44 + dataByteLength);
  const view = new DataView(buffer);

  const writeAscii = (offset, str) => {
    for (let i = 0; i < str.length; i++) {
      view.setUint8(offset + i, str.charCodeAt(i));
    }
  };

  writeAscii(0, "RIFF");
  view.setUint32(4, 36 + dataByteLength, true);
  writeAscii(8, "WAVE");
  writeAscii(12, "fmt ");
  view.setUint32(16, 16, true); // PCM format chunk size
  view.setUint16(20, 1, true); // PCM = 1
  view.setUint16(22, 1, true); // Mono = 1
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true); // Byte rate
  view.setUint16(32, 2, true); // Block align
  view.setUint16(34, 16, true); // Bits per sample
  writeAscii(36, "data");
  view.setUint32(40, dataByteLength, true);

  let offset = 44;
  for (const chunk of chunks) {
    for (let i = 0; i < chunk.length; i++) {
      view.setInt16(offset, chunk[i], true);
      offset += 2;
    }
  }

  return new Blob([buffer], { type: "audio/wav" });
}

function computeInt16Rms(int16View) {
  if (!int16View || int16View.length === 0) return 0;
  let sumSq = 0;
  for (let i = 0; i < int16View.length; i++) {
    const s = int16View[i] / 32768;
    sumSq += s * s;
  }
  return Math.sqrt(sumSq / int16View.length);
}

export default function Live({ notify, onOpenDashboard }) {
  const [transportMode, setTransportMode] = useState("checking"); // checking | ws | http
  const [wsStatus, setWsStatus] = useState("connecting"); // connecting | connected | disconnected | error
  const [cloudReady, setCloudReady] = useState(true);
  const [modelName, setModelName] = useState("");
  const [isRecording, setIsRecording] = useState(false);
  const [micLevel, setMicLevel] = useState(0);
  const [micError, setMicError] = useState("");
  const [wsError, setWsError] = useState("");

  // Settings
  const [language, setLanguage] = useState("auto");
  const [romanize, setRomanize] = useState(false);
  const [saveSession, setSaveSession] = useState(true);
  const [sessionTitle, setSessionTitle] = useState("");

  // Transcript state
  const [finalSegments, setFinalSegments] = useState([]);
  const [partialText, setPartialText] = useState("");
  const [isProcessing, setIsProcessing] = useState(false);
  const [detectedLanguage, setDetectedLanguage] = useState("");
  const [lastConfidence, setLastConfidence] = useState(null);
  const [savedSessionId, setSavedSessionId] = useState(null);

  // Refs for WebSocket & audio pipeline
  const wsRef = useRef(null);
  const reconnectTimerRef = useRef(null);
  const audioContextRef = useRef(null);
  const workletNodeRef = useRef(null);
  const streamRef = useRef(null);
  const isRecordingRef = useRef(false);
  const shouldReconnectRef = useRef(true);

  // Refs for HTTP chunk streaming + browser-side VAD
  const pcmChunksRef = useRef([]);
  const prerollChunksRef = useRef([]);
  const speechDetectedRef = useRef(false);
  const silenceMsRef = useRef(0);
  const sincePartialMsRef = useRef(0);
  const httpInFlightRef = useRef(false);
  const httpSessionIdRef = useRef(null);

  const settingsRef = useRef({ language, romanize, saveSession, sessionTitle });
  useEffect(() => {
    settingsRef.current = { language, romanize, saveSession, sessionTitle };
  }, [language, romanize, saveSession, sessionTitle]);

  useEffect(() => {
    isRecordingRef.current = isRecording;
  }, [isRecording]);

  const connectWebSocket = useCallback(() => {
    if (
      wsRef.current &&
      (wsRef.current.readyState === WebSocket.OPEN ||
        wsRef.current.readyState === WebSocket.CONNECTING)
    ) {
      return;
    }

    setWsStatus("connecting");
    setWsError("");

    const ws = new WebSocket(getWebSocketUrl());
    ws.binaryType = "arraybuffer";
    wsRef.current = ws;

    ws.onopen = () => {
      setWsStatus("connected");
      setWsError("");
      if (isRecordingRef.current) {
        const cur = settingsRef.current;
        ws.send(
          JSON.stringify({
            type: "start",
            language: cur.language,
            romanize: cur.romanize,
            save_session: cur.saveSession,
            title: cur.sessionTitle.trim() || undefined,
          })
        );
      }
    };

    ws.onmessage = (event) => {
      try {
        const msg = JSON.parse(event.data);
        if (msg.type === "partial") {
          setIsProcessing(false);
          setPartialText(msg.text || "");
        } else if (msg.type === "final") {
          setIsProcessing(false);
          setPartialText("");
          if (msg.text) {
            setFinalSegments((prev) => [...prev, msg.text]);
          }
          if (msg.language) setDetectedLanguage(msg.language);
          if (msg.confidence != null) setLastConfidence(msg.confidence);
          if (msg.id != null) {
            setSavedSessionId(msg.id);
            notify?.(`Saved to History (#${msg.id})`, "success");
          }
        } else if (msg.type === "status") {
          if (msg.status === "processing") {
            setIsProcessing(true);
          } else if (msg.status === "stopped") {
            setIsProcessing(false);
            if (msg.session_id) {
              setSavedSessionId(msg.session_id);
              notify?.(`Session #${msg.session_id} saved`, "success");
            }
          }
        } else if (msg.type === "error") {
          setIsProcessing(false);
          setWsError(msg.message || "Streaming error");
          notify?.(msg.message || "Transcription error", "error");
        }
      } catch {
        // Ignore malformed messages
      }
    };

    ws.onerror = () => {
      setWsStatus("error");
      setWsError("WebSocket connection error. Is the backend running?");
    };

    ws.onclose = () => {
      setWsStatus("disconnected");
      if (shouldReconnectRef.current) {
        reconnectTimerRef.current = setTimeout(() => {
          connectWebSocket();
        }, 2000);
      }
    };
  }, [notify]);

  const initTransport = useCallback(async () => {
    setWsError("");
    try {
      const health = await getHealth();
      setModelName(health?.whisper_model || "");
      if (health && health.websocket_supported === false) {
        setTransportMode("http");
        const configured = health.groq_configured !== false;
        setCloudReady(configured);
        setWsStatus("connected");
        if (!configured) {
          setWsError(
            "GROQ_API_KEY is not configured on the server. Add GROQ_API_KEY in Vercel Environment Variables and redeploy."
          );
        }
        return;
      }
    } catch {
      // Fall back to WebSocket attempt if /health is unreachable
    }

    setTransportMode("ws");
    shouldReconnectRef.current = true;
    connectWebSocket();
  }, [connectWebSocket]);

  useEffect(() => {
    initTransport();
    return () => {
      shouldReconnectRef.current = false;
      if (reconnectTimerRef.current) clearTimeout(reconnectTimerRef.current);
      stopAudioPipeline();
      if (wsRef.current) {
        wsRef.current.close();
        wsRef.current = null;
      }
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Push live language / transliteration changes to active WebSocket session
  useEffect(() => {
    if (
      transportMode === "ws" &&
      isRecording &&
      wsRef.current?.readyState === WebSocket.OPEN
    ) {
      wsRef.current.send(
        JSON.stringify({
          type: "config",
          language,
          romanize,
        })
      );
    }
  }, [language, romanize, isRecording, transportMode]);

  const sendHttpChunk = useCallback(
    async (chunksToSend, isFinal) => {
      if (!chunksToSend || chunksToSend.length === 0) return;
      httpInFlightRef.current = true;
      setIsProcessing(true);
      try {
        const wavBlob = encodePcm16Wav(chunksToSend, 16000);
        const cur = settingsRef.current;
        const res = await transcribeAudioChunk({
          wavBlob,
          language: cur.language,
          romanize: cur.romanize,
          isFinal,
          saveSession: cur.saveSession,
          sessionId: httpSessionIdRef.current,
          title: cur.sessionTitle,
        });

        setWsError("");
        if (!isFinal) {
          if (isRecordingRef.current && res?.text) {
            setPartialText(res.text);
          }
        } else {
          setPartialText("");
          if (res?.text) {
            setFinalSegments((prev) => [...prev, res.text]);
          }
          if (res?.language) setDetectedLanguage(res.language);
          if (res?.confidence != null) setLastConfidence(res.confidence);
          if (res?.id != null) {
            if (cur.saveSession) {
              httpSessionIdRef.current = res.id;
            }
            setSavedSessionId(res.id);
            notify?.(`Saved to History (#${res.id})`, "success");
          }
        }
      } catch (err) {
        setWsError(err.message || "Transcription request failed");
        notify?.(err.message || "Transcription failed", "error");
      } finally {
        httpInFlightRef.current = false;
        setIsProcessing(false);
      }
    },
    [notify]
  );

  function handleHttpPcmChunk(arrayBuffer) {
    const int16 = new Int16Array(arrayBuffer);
    if (int16.length === 0) return;

    const rms = computeInt16Rms(int16);
    const SPEECH_THRESHOLD = 0.008;

    if (rms >= SPEECH_THRESHOLD) {
      if (!speechDetectedRef.current) {
        if (prerollChunksRef.current.length > 0) {
          pcmChunksRef.current.push(...prerollChunksRef.current);
          prerollChunksRef.current = [];
        }
        speechDetectedRef.current = true;
      }
      pcmChunksRef.current.push(int16);
      silenceMsRef.current = 0;
      sincePartialMsRef.current += 250;
    } else if (speechDetectedRef.current) {
      pcmChunksRef.current.push(int16);
      silenceMsRef.current += 250;
    } else {
      prerollChunksRef.current.push(int16);
      if (prerollChunksRef.current.length > 2) {
        prerollChunksRef.current.shift();
      }
      return;
    }

    if (httpInFlightRef.current || !speechDetectedRef.current) {
      return;
    }

    const totalMs = pcmChunksRef.current.length * 250;
    const pauseDetected = silenceMsRef.current >= 750;
    const maxBufferReached = totalMs >= 25000;

    if ((pauseDetected || maxBufferReached) && totalMs >= 450) {
      const toFinalize = pcmChunksRef.current;
      pcmChunksRef.current = [];
      speechDetectedRef.current = false;
      silenceMsRef.current = 0;
      sincePartialMsRef.current = 0;
      sendHttpChunk(toFinalize, true);
    } else if (sincePartialMsRef.current >= 1500 && totalMs >= 500) {
      const snapshot = [...pcmChunksRef.current];
      sincePartialMsRef.current = 0;
      sendHttpChunk(snapshot, false);
    }
  }

  function stopAudioPipeline() {
    if (workletNodeRef.current) {
      try {
        workletNodeRef.current.port.postMessage({ type: "flush" });
        workletNodeRef.current.disconnect();
      } catch {
        // ignore
      }
      workletNodeRef.current = null;
    }
    if (audioContextRef.current) {
      audioContextRef.current.close().catch(() => {});
      audioContextRef.current = null;
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }
    setMicLevel(0);
  }

  async function startRecording() {
    setMicError("");
    setWsError("");

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      setMicError(
        "Microphone capture is not supported in this browser or requires HTTPS / localhost."
      );
      return;
    }

    if (transportMode === "ws") {
      if (!wsRef.current || wsRef.current.readyState !== WebSocket.OPEN) {
        connectWebSocket();
        setWsError("Connecting to transcription server... please try again in a moment.");
        return;
      }
    } else if (transportMode === "http" && !cloudReady) {
      setWsError(
        "GROQ_API_KEY is not configured on the server. Add it in Vercel Environment Variables and redeploy."
      );
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
      });
      streamRef.current = stream;

      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      const audioContext = new AudioCtx();
      audioContextRef.current = audioContext;
      if (audioContext.state === "suspended") {
        await audioContext.resume();
      }

      if (!audioContext.audioWorklet) {
        throw new Error("AudioWorklet is not supported in this browser.");
      }

      await audioContext.audioWorklet.addModule(workletUrl);

      const source = audioContext.createMediaStreamSource(stream);
      const workletNode = new AudioWorkletNode(audioContext, "pcm16-downsampler");
      workletNodeRef.current = workletNode;

      const silentGain = audioContext.createGain();
      silentGain.gain.value = 0;

      if (transportMode === "ws") {
        wsRef.current.send(
          JSON.stringify({
            type: "start",
            language,
            romanize,
            save_session: saveSession,
            title: sessionTitle.trim() || undefined,
          })
        );
      } else {
        pcmChunksRef.current = [];
        prerollChunksRef.current = [];
        speechDetectedRef.current = false;
        silenceMsRef.current = 0;
        sincePartialMsRef.current = 0;
        httpSessionIdRef.current = null;
      }

      workletNode.port.onmessage = (event) => {
        const data = event.data;
        if (!data) return;
        if (data.type === "level") {
          const pct = Math.min(100, Math.round(data.rms * 380));
          setMicLevel(pct);
        } else if (data.type === "audio") {
          if (transportMode === "ws") {
            if (wsRef.current?.readyState === WebSocket.OPEN) {
              wsRef.current.send(data.buffer);
            }
          } else {
            handleHttpPcmChunk(data.buffer);
          }
        }
      };

      source.connect(workletNode);
      workletNode.connect(silentGain);
      silentGain.connect(audioContext.destination);

      setPartialText("");
      setIsRecording(true);
    } catch (err) {
      stopAudioPipeline();
      if (err.name === "NotAllowedError" || err.name === "PermissionDeniedError") {
        setMicError(
          "Microphone permission was denied. Please allow mic access in your browser settings and try again."
        );
      } else if (err.name === "NotFoundError") {
        setMicError("No microphone device was found on this system.");
      } else {
        setMicError(err.message || "Failed to access microphone.");
      }
    }
  }

  function stopRecording() {
    stopAudioPipeline();
    setIsRecording(false);
    if (transportMode === "ws") {
      if (wsRef.current?.readyState === WebSocket.OPEN) {
        setTimeout(() => {
          if (wsRef.current?.readyState === WebSocket.OPEN) {
            wsRef.current.send(JSON.stringify({ type: "stop" }));
          }
        }, 60);
      }
    } else {
      setTimeout(() => {
        const remaining = pcmChunksRef.current;
        const hadSpeech = speechDetectedRef.current;
        pcmChunksRef.current = [];
        prerollChunksRef.current = [];
        speechDetectedRef.current = false;
        silenceMsRef.current = 0;
        sincePartialMsRef.current = 0;
        if (hadSpeech && remaining.length >= 2) {
          sendHttpChunk(remaining, true);
        }
      }, 80);
    }
  }

  function handleToggleMic() {
    if (isRecording) {
      stopRecording();
    } else {
      startRecording();
    }
  }

  function handleClearTranscript() {
    setFinalSegments([]);
    setPartialText("");
    setDetectedLanguage("");
    setLastConfidence(null);
    setSavedSessionId(null);
    httpSessionIdRef.current = null;
  }

  async function handleCopyLive() {
    const fullText = [...finalSegments, partialText].filter(Boolean).join(" ").trim();
    if (!fullText) return;
    try {
      await navigator.clipboard.writeText(fullText);
      notify?.("Copied live transcript to clipboard", "success");
    } catch {
      notify?.("Clipboard permission denied", "error");
    }
  }

  const combinedFinalText = finalSegments.join(" ");

  const statusBadgeText =
    transportMode === "http"
      ? cloudReady
        ? `Cloud STT ready${modelName ? ` (${modelName})` : ""}`
        : "Cloud STT: missing GROQ_API_KEY"
      : transportMode === "checking"
        ? "Connecting..."
        : `WS: ${wsStatus}`;

  const statusDotClass =
    transportMode === "http"
      ? cloudReady
        ? "connected"
        : "active"
      : wsStatus === "connected"
        ? "connected"
        : isRecording
          ? "active"
          : "";

  return (
    <div>
      <div className="page-header">
        <div>
          <h2 className="page-title">Live Transcribe</h2>
          <p className="page-desc">
            Speak naturally in Hindi, English, or Hinglish. Pauses auto-finalize and save to
            PostgreSQL.
          </p>
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: "0.6rem" }}>
          <span className="badge badge-muted">
            <span className={`rec-dot ${statusDotClass}`} />
            {statusBadgeText}
          </span>
          {transportMode === "ws" && wsStatus !== "connected" && (
            <button className="btn btn-sm" onClick={connectWebSocket}>
              Reconnect
            </button>
          )}
        </div>
      </div>

      {micError && (
        <div className="alert alert-error" role="alert">
          <span>{micError}</span>
          <button className="btn btn-sm" onClick={() => setMicError("")}>
            Dismiss
          </button>
        </div>
      )}

      {wsError && (
        <div className="alert alert-warning" role="alert">
          <span>{wsError}</span>
          <button
            className="btn btn-sm"
            onClick={transportMode === "ws" ? connectWebSocket : initTransport}
          >
            {transportMode === "ws" ? "Reconnect" : "Retry"}
          </button>
        </div>
      )}

      <div className="live-grid">
        <div className="card mic-panel">
          <div className="mic-btn-wrap">
            <button
              className={`mic-btn ${isRecording ? "recording" : ""}`}
              onClick={handleToggleMic}
              aria-pressed={isRecording}
            >
              <span style={{ fontSize: "1.45rem" }}>{isRecording ? "■" : "🎙"}</span>
              <span>{isRecording ? "Stop" : "Start Mic"}</span>
            </button>

            <div className="rec-indicator">
              <span className={`rec-dot ${isRecording ? "active" : ""}`} />
              <span>{isRecording ? "Recording (16kHz PCM16)" : "Idle — ready to record"}</span>
            </div>

            <div style={{ width: "100%" }}>
              <div
                style={{
                  display: "flex",
                  justifyContent: "space-between",
                  fontSize: "0.75rem",
                  color: "var(--text-muted)",
                  marginBottom: "0.25rem",
                }}
              >
                <span>Input Level</span>
                <span>{micLevel}%</span>
              </div>
              <div className="meter-track" aria-label="Microphone audio level">
                <div className="meter-fill" style={{ width: `${micLevel}%` }} />
              </div>
            </div>
          </div>

          <div className="field-group">
            <label className="field-label" htmlFor="lang-select">
              Language Mode
            </label>
            <select
              id="lang-select"
              className="select"
              value={language}
              onChange={(e) => setLanguage(e.target.value)}
            >
              <option value="auto">Auto-detect (Hinglish / Multilingual)</option>
              <option value="hi">Hindi (hi)</option>
              <option value="en">English (en)</option>
            </select>
          </div>

          <div className="field-group">
            <label className="field-label" htmlFor="session-title">
              Session Title (optional)
            </label>
            <input
              id="session-title"
              className="input"
              placeholder="e.g. Daily Standup (auto-named if blank)"
              value={sessionTitle}
              onChange={(e) => setSessionTitle(e.target.value)}
              disabled={isRecording}
            />
          </div>

          <label className="checkbox-row">
            <input
              type="checkbox"
              checked={romanize}
              onChange={(e) => setRomanize(e.target.checked)}
            />
            <span>Romanize Devanagari Hindi to Latin script</span>
          </label>

          <label className="checkbox-row">
            <input
              type="checkbox"
              checked={saveSession}
              onChange={(e) => setSaveSession(e.target.checked)}
              disabled={isRecording}
            />
            <span>Save recording session as one combined record</span>
          </label>
        </div>

        <div className="card">
          <div
            style={{
              display: "flex",
              alignItems: "center",
              justifyContent: "space-between",
              gap: "0.75rem",
              marginBottom: "0.9rem",
              flexWrap: "wrap",
            }}
          >
            <div style={{ display: "flex", alignItems: "center", gap: "0.5rem", flexWrap: "wrap" }}>
              <strong>Live Transcript</strong>
              {isProcessing && (
                <span className="badge badge-hi">Transcribing...</span>
              )}
              {detectedLanguage && (
                <span className="badge">Detected: {detectedLanguage}</span>
              )}
              {lastConfidence != null && (
                <span className="badge badge-en">
                  Confidence: {(lastConfidence * 100).toFixed(0)}%
                </span>
              )}
              {savedSessionId != null && (
                <button className="btn btn-sm" onClick={onOpenDashboard}>
                  Saved #{savedSessionId} · View in Dashboard
                </button>
              )}
            </div>

            <div style={{ display: "flex", gap: "0.5rem" }}>
              <button
                className="btn btn-sm"
                onClick={handleCopyLive}
                disabled={!combinedFinalText && !partialText}
              >
                Copy
              </button>
              <button
                className="btn btn-sm"
                onClick={handleClearTranscript}
                disabled={isRecording || (!combinedFinalText && !partialText)}
              >
                Clear
              </button>
            </div>
          </div>

          <div className="transcript-box" aria-live="polite">
            {!combinedFinalText && !partialText ? (
              <span className="transcript-placeholder">
                Press "Start Mic" and start speaking. Interim text appears in gray italic and
                finalized segments persist automatically after each ~700ms pause.
              </span>
            ) : (
              <>
                {combinedFinalText && (
                  <span className="transcript-final">{combinedFinalText}</span>
                )}
                {combinedFinalText && partialText && " "}
                {partialText && (
                  <span className="transcript-partial">{partialText}</span>
                )}
              </>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
