import React, { useCallback, useEffect, useState } from "react";
import {
  createTranscription,
  deleteTranscription,
  getExportUrl,
  listTranscriptions,
  updateTranscription,
} from "../api.js";

function formatDuration(seconds) {
  const s = Number(seconds || 0);
  if (s < 60) return `${s.toFixed(1)}s`;
  const mins = Math.floor(s / 60);
  const rem = Math.round(s % 60);
  return `${mins}m ${rem}s`;
}

function formatDate(isoString) {
  if (!isoString) return "—";
  return new Date(isoString).toLocaleString();
}

function LanguageBadge({ language }) {
  const lang = (language || "unknown").toLowerCase();
  const cls =
    lang === "hi"
      ? "badge badge-hi"
      : lang === "en"
        ? "badge badge-en"
        : "badge badge-muted";
  return <span className={cls}>{lang}</span>;
}

export default function Dashboard({ notify, onNavigateLive }) {
  const [items, setItems] = useState([]);
  const [total, setTotal] = useState(0);
  const [totalPages, setTotalPages] = useState(1);

  const [page, setPage] = useState(1);
  const [pageSize, setPageSize] = useState(10);
  const [searchInput, setSearchInput] = useState("");
  const [query, setQuery] = useState("");
  const [language, setLanguage] = useState("all");
  const [sort, setSort] = useState("desc");

  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  // Modals
  const [viewing, setViewing] = useState(null);
  const [editing, setEditing] = useState(null);
  const [editForm, setEditForm] = useState({ title: "", text: "", detected_language: "" });
  const [savingEdit, setSavingEdit] = useState(false);

  const [creating, setCreating] = useState(false);
  const [createForm, setCreateForm] = useState({
    title: "",
    text: "",
    detected_language: "hi",
    duration_seconds: "0",
  });
  const [savingCreate, setSavingCreate] = useState(false);

  const [deletingItem, setDeletingItem] = useState(null);
  const [deletingBusy, setDeletingBusy] = useState(false);

  const fetchList = useCallback(async () => {
    setLoading(true);
    setError("");
    try {
      const data = await listTranscriptions({
        page,
        pageSize,
        q: query,
        language,
        sort,
      });
      setItems(data.items || []);
      setTotal(data.total || 0);
      setTotalPages(data.total_pages || 1);
    } catch (err) {
      setError(err.message || "Failed to load transcriptions");
    } finally {
      setLoading(false);
    }
  }, [page, pageSize, query, language, sort]);

  useEffect(() => {
    fetchList();
  }, [fetchList]);

  // Debounce search input
  useEffect(() => {
    const timer = setTimeout(() => {
      setPage(1);
      setQuery(searchInput);
    }, 300);
    return () => clearTimeout(timer);
  }, [searchInput]);

  async function handleCopy(item) {
    try {
      await navigator.clipboard.writeText(item.text);
      notify?.("Copied transcription text to clipboard", "success");
    } catch {
      notify?.("Clipboard permission denied", "error");
    }
  }

  function handleSpeak(item) {
    if (!("speechSynthesis" in window)) {
      notify?.("Text-to-speech is not supported in this browser", "error");
      return;
    }
    window.speechSynthesis.cancel();
    const utterance = new SpeechSynthesisUtterance(item.text);
    utterance.lang = /[\u0900-\u097F]/.test(item.text) ? "hi-IN" : "en-IN";
    window.speechSynthesis.speak(utterance);
  }

  function openEditModal(item) {
    setEditing(item);
    setEditForm({
      title: item.title || "",
      text: item.text || "",
      detected_language: item.detected_language || "",
    });
  }

  async function handleSaveEdit(e) {
    e.preventDefault();
    if (!editing) return;
    if (!editForm.title.trim() || !editForm.text.trim()) {
      notify?.("Title and text are required", "error");
      return;
    }
    setSavingEdit(true);
    try {
      await updateTranscription(editing.id, {
        title: editForm.title.trim(),
        text: editForm.text.trim(),
        detected_language: editForm.detected_language.trim() || null,
      });
      notify?.("Transcription updated", "success");
      setEditing(null);
      await fetchList();
    } catch (err) {
      notify?.(err.message || "Update failed", "error");
    } finally {
      setSavingEdit(false);
    }
  }

  async function handleCreate(e) {
    e.preventDefault();
    if (!createForm.text.trim()) {
      notify?.("Transcription text is required", "error");
      return;
    }
    setSavingCreate(true);
    try {
      await createTranscription({
        title: createForm.title.trim() || null,
        text: createForm.text.trim(),
        detected_language: createForm.detected_language.trim() || null,
        duration_seconds: Math.max(0, Number(createForm.duration_seconds) || 0),
      });
      notify?.("Transcription created", "success");
      setCreating(false);
      setCreateForm({ title: "", text: "", detected_language: "hi", duration_seconds: "0" });
      setPage(1);
      await fetchList();
    } catch (err) {
      notify?.(err.message || "Create failed", "error");
    } finally {
      setSavingCreate(false);
    }
  }

  async function handleConfirmDelete() {
    if (!deletingItem) return;
    setDeletingBusy(true);
    try {
      await deleteTranscription(deletingItem.id);
      notify?.(`Deleted "${deletingItem.title}"`, "success");
      setDeletingItem(null);
      if (items.length === 1 && page > 1) {
        setPage((p) => p - 1);
      } else {
        await fetchList();
      }
    } catch (err) {
      notify?.(err.message || "Delete failed", "error");
    } finally {
      setDeletingBusy(false);
    }
  }

  return (
    <div>
      <div className="page-header">
        <div>
          <h2 className="page-title">Transcription History</h2>
          <p className="page-desc">
            Search, inspect, edit, export, and manage your saved multilingual transcriptions.
          </p>
        </div>
        <div style={{ display: "flex", gap: "0.6rem", flexWrap: "wrap" }}>
          <button className="btn" onClick={fetchList} disabled={loading}>
            Refresh
          </button>
          <button className="btn btn-primary" onClick={() => setCreating(true)}>
            + New transcription
          </button>
        </div>
      </div>

      <div className="card">
        <div className="filters-bar">
          <input
            className="input"
            type="search"
            placeholder="Search by title or transcript text..."
            value={searchInput}
            onChange={(e) => setSearchInput(e.target.value)}
            aria-label="Search transcriptions"
          />
          <select
            className="select"
            value={language}
            onChange={(e) => {
              setPage(1);
              setLanguage(e.target.value);
            }}
            aria-label="Filter by language"
          >
            <option value="all">All languages</option>
            <option value="hi">Hindi / Hinglish (hi)</option>
            <option value="en">English (en)</option>
          </select>
          <select
            className="select"
            value={sort}
            onChange={(e) => {
              setPage(1);
              setSort(e.target.value);
            }}
            aria-label="Sort order"
          >
            <option value="desc">Newest first</option>
            <option value="asc">Oldest first</option>
          </select>
          <select
            className="select"
            value={pageSize}
            onChange={(e) => {
              setPage(1);
              setPageSize(Number(e.target.value));
            }}
            aria-label="Rows per page"
          >
            <option value={10}>10 / page</option>
            <option value={25}>25 / page</option>
            <option value={50}>50 / page</option>
          </select>
        </div>

        {error && (
          <div className="alert alert-error" role="alert">
            <span>{error}</span>
            <button className="btn btn-sm" onClick={fetchList}>
              Retry
            </button>
          </div>
        )}

        {loading ? (
          <div className="empty-state">Loading transcriptions...</div>
        ) : items.length === 0 ? (
          <div className="empty-state">
            <p style={{ marginBottom: "0.9rem" }}>
              {query || language !== "all"
                ? "No transcriptions match your current filters."
                : "No transcriptions saved yet."}
            </p>
            <div style={{ display: "flex", gap: "0.6rem", justifyContent: "center" }}>
              {onNavigateLive && (
                <button className="btn btn-primary" onClick={onNavigateLive}>
                  Start Live Recording
                </button>
              )}
              <button className="btn" onClick={() => setCreating(true)}>
                Create Manually
              </button>
            </div>
          </div>
        ) : (
          <>
            <div className="table-wrap">
              <table className="table">
                <thead>
                  <tr>
                    <th>Title</th>
                    <th>Preview</th>
                    <th>Language</th>
                    <th>Duration</th>
                    <th>Created</th>
                    <th>Actions</th>
                  </tr>
                </thead>
                <tbody>
                  {items.map((item) => (
                    <tr key={item.id}>
                      <td>
                        <div style={{ fontWeight: 600 }}>{item.title}</div>
                        <div style={{ fontSize: "0.76rem", color: "var(--text-dim)" }}>
                          #{item.id}
                          {item.confidence != null
                            ? ` · ${(item.confidence * 100).toFixed(0)}% conf`
                            : ""}
                        </div>
                      </td>
                      <td>
                        <div className="preview-text">{item.text}</div>
                      </td>
                      <td>
                        <LanguageBadge language={item.detected_language} />
                      </td>
                      <td>{formatDuration(item.duration_seconds)}</td>
                      <td style={{ whiteSpace: "nowrap", fontSize: "0.84rem" }}>
                        {formatDate(item.created_at)}
                      </td>
                      <td>
                        <div className="actions-cell">
                          <button className="btn btn-sm" onClick={() => setViewing(item)}>
                            View
                          </button>
                          <button className="btn btn-sm" onClick={() => handleSpeak(item)}>
                            Play
                          </button>
                          <button className="btn btn-sm" onClick={() => openEditModal(item)}>
                            Edit
                          </button>
                          <button className="btn btn-sm" onClick={() => handleCopy(item)}>
                            Copy
                          </button>
                          <a
                            className="btn btn-sm"
                            href={getExportUrl(item.id, "txt")}
                            download
                          >
                            TXT
                          </a>
                          <a
                            className="btn btn-sm"
                            href={getExportUrl(item.id, "json")}
                            download
                          >
                            JSON
                          </a>
                          <button
                            className="btn btn-sm btn-danger"
                            onClick={() => setDeletingItem(item)}
                          >
                            Delete
                          </button>
                        </div>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div className="pagination">
              <span>
                Showing {items.length} of {total} transcription{total === 1 ? "" : "s"}
              </span>
              <div style={{ display: "flex", alignItems: "center", gap: "0.5rem" }}>
                <button
                  className="btn btn-sm"
                  disabled={page <= 1}
                  onClick={() => setPage((p) => Math.max(1, p - 1))}
                >
                  Previous
                </button>
                <span>
                  Page {page} of {totalPages}
                </span>
                <button
                  className="btn btn-sm"
                  disabled={page >= totalPages}
                  onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
                >
                  Next
                </button>
              </div>
            </div>
          </>
        )}
      </div>

      {/* View Modal */}
      {viewing && (
        <div className="modal-backdrop" onClick={() => setViewing(null)}>
          <div className="modal" onClick={(e) => e.stopPropagation()}>
            <div className="modal-header">
              <div>
                <h3 className="modal-title">{viewing.title}</h3>
                <div style={{ fontSize: "0.8rem", color: "var(--text-muted)", marginTop: "0.2rem" }}>
                  #{viewing.id} · Language: {viewing.detected_language || "unknown"} · Duration:{" "}
                  {formatDuration(viewing.duration_seconds)}
                  {viewing.confidence != null
                    ? ` · Confidence: ${(viewing.confidence * 100).toFixed(1)}%`
                    : ""}
                </div>
              </div>
              <button className="btn btn-sm" onClick={() => setViewing(null)}>
                Close
              </button>
            </div>
            <div
              style={{
                background: "var(--bg-input)",
                border: "1px solid var(--border)",
                borderRadius: "var(--radius-sm)",
                padding: "1rem",
                whiteSpace: "pre-wrap",
                maxHeight: "360px",
                overflowY: "auto",
              }}
            >
              {viewing.text}
            </div>
            <div className="modal-footer">
              <button className="btn" onClick={() => handleCopy(viewing)}>
                Copy Text
              </button>
              <a className="btn" href={getExportUrl(viewing.id, "txt")} download>
                Export TXT
              </a>
              <a className="btn" href={getExportUrl(viewing.id, "json")} download>
                Export JSON
              </a>
              <button
                className="btn btn-primary"
                onClick={() => {
                  const target = viewing;
                  setViewing(null);
                  openEditModal(target);
                }}
              >
                Edit
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Edit Modal */}
      {editing && (
        <div className="modal-backdrop" onClick={() => setEditing(null)}>
          <div className="modal" onClick={(e) => e.stopPropagation()}>
            <div className="modal-header">
              <h3 className="modal-title">Edit Transcription #{editing.id}</h3>
              <button className="btn btn-sm" onClick={() => setEditing(null)}>
                Cancel
              </button>
            </div>
            <form onSubmit={handleSaveEdit} style={{ display: "grid", gap: "0.9rem" }}>
              <div className="field-group">
                <label className="field-label">Title</label>
                <input
                  className="input"
                  value={editForm.title}
                  onChange={(e) => setEditForm((f) => ({ ...f, title: e.target.value }))}
                  required
                />
              </div>
              <div className="field-group">
                <label className="field-label">Detected Language</label>
                <input
                  className="input"
                  placeholder="e.g. hi, en"
                  value={editForm.detected_language}
                  onChange={(e) =>
                    setEditForm((f) => ({ ...f, detected_language: e.target.value }))
                  }
                />
              </div>
              <div className="field-group">
                <label className="field-label">Transcript Text</label>
                <textarea
                  className="textarea"
                  rows={7}
                  value={editForm.text}
                  onChange={(e) => setEditForm((f) => ({ ...f, text: e.target.value }))}
                  required
                />
              </div>
              <div className="modal-footer">
                <button type="button" className="btn" onClick={() => setEditing(null)}>
                  Cancel
                </button>
                <button type="submit" className="btn btn-primary" disabled={savingEdit}>
                  {savingEdit ? "Saving..." : "Save Changes"}
                </button>
              </div>
            </form>
          </div>
        </div>
      )}

      {/* Create Modal */}
      {creating && (
        <div className="modal-backdrop" onClick={() => setCreating(false)}>
          <div className="modal" onClick={(e) => e.stopPropagation()}>
            <div className="modal-header">
              <h3 className="modal-title">New Transcription</h3>
              <button className="btn btn-sm" onClick={() => setCreating(false)}>
                Cancel
              </button>
            </div>
            <form onSubmit={handleCreate} style={{ display: "grid", gap: "0.9rem" }}>
              <div className="field-group">
                <label className="field-label">Title (optional)</label>
                <input
                  className="input"
                  placeholder="Leave blank for 'Untitled - <timestamp>'"
                  value={createForm.title}
                  onChange={(e) => setCreateForm((f) => ({ ...f, title: e.target.value }))}
                />
              </div>
              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "0.75rem" }}>
                <div className="field-group">
                  <label className="field-label">Language</label>
                  <select
                    className="select"
                    value={createForm.detected_language}
                    onChange={(e) =>
                      setCreateForm((f) => ({ ...f, detected_language: e.target.value }))
                    }
                  >
                    <option value="hi">Hindi / Hinglish (hi)</option>
                    <option value="en">English (en)</option>
                    <option value="">Unknown</option>
                  </select>
                </div>
                <div className="field-group">
                  <label className="field-label">Duration (seconds)</label>
                  <input
                    className="input"
                    type="number"
                    min="0"
                    step="0.1"
                    value={createForm.duration_seconds}
                    onChange={(e) =>
                      setCreateForm((f) => ({ ...f, duration_seconds: e.target.value }))
                    }
                  />
                </div>
              </div>
              <div className="field-group">
                <label className="field-label">Text *</label>
                <textarea
                  className="textarea"
                  rows={6}
                  placeholder="Enter or paste transcription text..."
                  value={createForm.text}
                  onChange={(e) => setCreateForm((f) => ({ ...f, text: e.target.value }))}
                  required
                />
              </div>
              <div className="modal-footer">
                <button type="button" className="btn" onClick={() => setCreating(false)}>
                  Cancel
                </button>
                <button type="submit" className="btn btn-primary" disabled={savingCreate}>
                  {savingCreate ? "Creating..." : "Create Transcription"}
                </button>
              </div>
            </form>
          </div>
        </div>
      )}

      {/* Delete Confirmation Modal */}
      {deletingItem && (
        <div className="modal-backdrop" onClick={() => setDeletingItem(null)}>
          <div className="modal" style={{ maxWidth: 440 }} onClick={(e) => e.stopPropagation()}>
            <div className="modal-header">
              <h3 className="modal-title">Delete Transcription?</h3>
            </div>
            <p style={{ color: "var(--text-muted)", marginTop: 0 }}>
              Are you sure you want to permanently delete{" "}
              <strong style={{ color: "var(--text)" }}>{deletingItem.title}</strong> (#
              {deletingItem.id})? This cannot be undone.
            </p>
            <div className="modal-footer">
              <button className="btn" onClick={() => setDeletingItem(null)}>
                Cancel
              </button>
              <button
                className="btn btn-danger"
                onClick={handleConfirmDelete}
                disabled={deletingBusy}
              >
                {deletingBusy ? "Deleting..." : "Delete"}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
