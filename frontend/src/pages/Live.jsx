import React, { useCallback, useEffect, useRef, useState } from "react";
import { getWebSocketUrl } from "../api.js";
import workletUrl from "../audio/worklet.js?url";

export default function Live({ notify, onOpenDashboard }) {
  const [wsStatus, setWsStatus] = useState("connecting"); // connecting | connected | disconnected | error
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

  const wsRef = useRef(null);
  const reconnectTimerRef = useRef(null);
  const audioContextRef = useRef(null);
  const workletNodeRef = useRef(null);
  const streamRef = useRef(null);
  const isRecordingRef = useRef(false);
  const shouldReconnectRef = useRef(true);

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
      // If mic was already capturing across a reconnect, re-announce start
      if (isRecordingRef.current) {
        ws.send(
          JSON.stringify({
            type: "start",
            language,
            romanize,
            save_session: saveSession,
            title: sessionTitle.trim() || undefined,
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
  }, [language, notify, romanize, saveSession, sessionTitle]);

  useEffect(() => {
    shouldReconnectRef.current = true;
    connectWebSocket();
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

  // Push live language / transliteration changes to active session
  useEffect(() => {
    if (isRecording && wsRef.current?.readyState === WebSocket.OPEN) {
      wsRef.current.send(
        JSON.stringify({
          type: "config",
          language,
          romanize,
        })
      );
    }
  }, [language, romanize, isRecording]);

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

    if (!wsRef.current || wsRef.current.readyState !== WebSocket.OPEN) {
      connectWebSocket();
      setWsError("Connecting to transcription server... please try again in a moment.");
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

      if (!audioContext.audioWorklet) {
        throw new Error("AudioWorklet is not supported in this browser.");
      }

      await audioContext.audioWorklet.addModule(workletUrl);

      const source = audioContext.createMediaStreamSource(stream);
      const workletNode = new AudioWorkletNode(audioContext, "pcm16-downsampler");
      workletNodeRef.current = workletNode;

      // Connect through a silent gain node so Chrome keeps the AudioWorklet running
      const silentGain = audioContext.createGain();
      silentGain.gain.value = 0;

      wsRef.current.send(
        JSON.stringify({
          type: "start",
          language,
          romanize,
          save_session: saveSession,
          title: sessionTitle.trim() || undefined,
        })
      );

      workletNode.port.onmessage = (event) => {
        const data = event.data;
        if (!data) return;
        if (data.type === "level") {
          const pct = Math.min(100, Math.round(data.rms * 380));
          setMicLevel(pct);
        } else if (data.type === "audio") {
          if (wsRef.current?.readyState === WebSocket.OPEN) {
            wsRef.current.send(data.buffer);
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
    if (wsRef.current?.readyState === WebSocket.OPEN) {
      // Give the flushed tail chunk a moment to queue before sending stop
      setTimeout(() => {
        if (wsRef.current?.readyState === WebSocket.OPEN) {
          wsRef.current.send(JSON.stringify({ type: "stop" }));
        }
      }, 60);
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
            <span
              className={`rec-dot ${
                wsStatus === "connected" ? "connected" : isRecording ? "active" : ""
              }`}
            />
            WS: {wsStatus}
          </span>
          {wsStatus !== "connected" && (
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
          <button className="btn btn-sm" onClick={connectWebSocket}>
            Reconnect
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
