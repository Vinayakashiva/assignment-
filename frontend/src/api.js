const API_BASE = (import.meta.env.VITE_API_BASE_URL || "").replace(/\/$/, "");

async function handleResponse(res) {
  if (res.status === 204) {
    return null;
  }
  const contentType = res.headers.get("content-type") || "";
  const isJson = contentType.includes("application/json");
  const body = isJson ? await res.json() : await res.text();

  if (!res.ok) {
    const message =
      (isJson && (body?.detail || body?.message)) ||
      (typeof body === "string" && body) ||
      `Request failed (${res.status})`;
    throw new Error(typeof message === "string" ? message : JSON.stringify(message));
  }
  return body;
}

export async function getHealth() {
  const res = await fetch(`${API_BASE}/health`);
  return handleResponse(res);
}

export async function getGeminiLiveToken() {
  const res = await fetch(`${API_BASE}/api/gemini/token`, {
    method: "POST",
  });
  return handleResponse(res);
}

export async function transliterateText(text) {
  const res = await fetch(`${API_BASE}/api/transliterate`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text }),
  });
  return handleResponse(res);
}

export async function transcribeAudioChunk({
  wavBlob,
  language = "auto",
  romanize = false,
  isFinal = true,
  saveSession = true,
  sessionId = null,
  title = "",
}) {
  const form = new FormData();
  form.append("file", wavBlob, "chunk.wav");
  form.append("language", language);
  form.append("romanize", String(Boolean(romanize)));
  form.append("is_final", String(Boolean(isFinal)));
  form.append("save_session", String(Boolean(saveSession)));
  if (sessionId != null) {
    form.append("session_id", String(sessionId));
  }
  if (title && title.trim()) {
    form.append("title", title.trim());
  }

  const res = await fetch(`${API_BASE}/api/transcribe-chunk`, {
    method: "POST",
    body: form,
  });
  return handleResponse(res);
}

export async function listTranscriptions({
  page = 1,
  pageSize = 10,
  q = "",
  language = "",
  sort = "desc",
} = {}) {
  const params = new URLSearchParams({
    page: String(page),
    page_size: String(pageSize),
    sort,
  });
  if (q.trim()) params.set("q", q.trim());
  if (language && language !== "all") params.set("language", language);

  const res = await fetch(`${API_BASE}/api/transcriptions?${params.toString()}`);
  return handleResponse(res);
}

export async function getTranscription(id) {
  const res = await fetch(`${API_BASE}/api/transcriptions/${id}`);
  return handleResponse(res);
}

export async function createTranscription(payload) {
  const res = await fetch(`${API_BASE}/api/transcriptions`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  return handleResponse(res);
}

export async function updateTranscription(id, payload) {
  const res = await fetch(`${API_BASE}/api/transcriptions/${id}`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  return handleResponse(res);
}

export async function deleteTranscription(id) {
  const res = await fetch(`${API_BASE}/api/transcriptions/${id}`, {
    method: "DELETE",
  });
  return handleResponse(res);
}

export function getExportUrl(id, format = "txt") {
  return `${API_BASE}/api/transcriptions/${id}/export?format=${encodeURIComponent(format)}`;
}

export function getWebSocketUrl() {
  if (import.meta.env.VITE_WS_URL) {
    return import.meta.env.VITE_WS_URL;
  }
  if (API_BASE) {
    return `${API_BASE.replace(/^http/, "ws")}/ws/transcribe`;
  }
  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  return `${proto}//${window.location.host}/ws/transcribe`;
}
