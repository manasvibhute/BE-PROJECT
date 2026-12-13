import { useEffect, useRef, useState } from "react";

const API_BASE_URL = (
  import.meta.env.VITE_API_URL || "http://127.0.0.1:8001"
).replace(/\/$/, "");

function downloadReport(report) {
  const blob = new Blob([JSON.stringify(report, null, 2)], {
    type: "application/json",
  });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = "reliable-rag-report.json";
  link.click();
  URL.revokeObjectURL(url);
}

async function requestJson(path, options) {
  const response = await fetch(`${API_BASE_URL}${path}`, options);
  const data = await response.json();
  if (!response.ok) {
    throw new Error(data.detail || `Request failed (${response.status})`);
  }
  return data;
}

function StatusIndicator({ status }) {
  const label = {
    checking: "Checking API",
    online: "API online",
    offline: "API offline",
  }[status];

  return (
    <div className={`status ${status}`} role="status">
      <span className="status-dot" />
      {label}
    </div>
  );
}

function DocumentItem({ document, onDelete, deleting }) {
  return (
    <article className="document-item">
      <div className="document-badge" aria-hidden="true">PDF</div>
      <div className="document-details">
        <div className="document-name" title={document.doc_name}>
          {document.doc_name}
        </div>
        <div className="document-meta">
          {document.page_count} pages <span aria-hidden="true">·</span>{" "}
          {document.chunk_count} chunks
        </div>
      </div>
      <button
        className="delete-button"
        type="button"
        title={`Delete ${document.doc_name}`}
        aria-label={`Delete ${document.doc_name}`}
        disabled={deleting}
        onClick={() => onDelete(document)}
      >
        {deleting ? "…" : "×"}
      </button>
    </article>
  );
}

function FinalLabelCard({ claims, summary, report, onDownload }) {
  const verdicts = claims.filter((claim) => claim.verdict);
  if (verdicts.length === 0) return null;

  const tooltips = {
    SUPPORTED: "A passage in the documents states this.",
    CONTRADICTED: "A passage says something different.",
    UNSUPPORTED: "No passage states this. That does not mean it is false.",
    UNCERTAIN: "The signals disagree or are weak; check the source yourself.",
  };

  return (
    <section className="final-label-card" aria-label="Final label">
      <div className="claims-heading">
        <div>
          <p className="eyebrow">Final label</p>
          <h3>Claim results</h3>
        </div>
        {report && (
          <button
            className="download-button"
            type="button"
            onClick={() => onDownload(report)}
          >
            Download report (JSON)
          </button>
        )}
      </div>
      {summary?.summary && (
        <p className="claims-explanation">{summary.summary}</p>
      )}
      <div className="final-label-rows">
        {verdicts.map((claim) => {
          const verdict = claim.verdict;
          const reliability = Math.max(
            0,
            Math.min(100, Math.round(verdict.reliability_score * 100)),
          );
          return (
            <article className="final-label-row" key={claim.claim_id}>
              <div className="final-label-top">
                <span
                  className={`label-chip ${verdict.label.toLowerCase()}`}
                  title={tooltips[verdict.label]}
                >
                  {verdict.label.charAt(0) +
                    verdict.label.slice(1).toLowerCase()}
                </span>
                <strong>{claim.text}</strong>
              </div>
              <div className="reliability-row">
                <span
                  title="A combined score, not a probability. Thresholds are provisional."
                >
                  Score
                </span>
                <div className="reliability-bar">
                  <span style={{ width: `${reliability}%` }} />
                </div>
                <strong>{reliability}%</strong>
              </div>
              {Array.isArray(verdict.reasons) && verdict.reasons.length > 0 && (
                <ul className="verdict-reasons">
                  {verdict.reasons.map((reason) => (
                    <li key={reason}>{reason}</li>
                  ))}
                </ul>
              )}
              {verdict.source && (
                <p className="verdict-source">
                  {verdict.source.doc_name}, page {verdict.source.page_number}
                </p>
              )}
            </article>
          );
        })}
      </div>
    </section>
  );
}

function EvidenceCard({ claims }) {
  return (
    <section className="evidence-card" aria-label="Evidence found">
      <div className="claims-heading">
        <div>
          <p className="eyebrow">Evidence retrieval</p>
          <h3>Evidence found</h3>
        </div>
      </div>
      <p className="claims-explanation">
        For each fact, the documents were searched again to find the passages
        that match it best. A close match is not proof that the fact is true;
        that check comes next.
      </p>

      {claims.length === 0 ? (
        <p className="claims-empty">No factual claims were found.</p>
      ) : (
        <div className="evidence-claims">
          {claims.map((claim) => {
            const evidence = Array.isArray(claim.evidence) ? claim.evidence : [];
            return (
              <details className="evidence-block" key={claim.claim_id}>
                <summary>
                  <span className="claim-id">{claim.claim_id}</span>
                  <span className="evidence-summary-text">
                    <strong>{claim.text}</strong>
                    <small>
                      {evidence.length === 0
                        ? "No matching passage found"
                        : `${evidence.length} ${evidence.length === 1 ? "passage" : "passages"} found`}
                    </small>
                  </span>
                  <span className="details-chevron" aria-hidden="true">⌄</span>
                </summary>
                {claim.nli_summary && (
                  <div className="nli-summary-lines">
                    {claim.nli_summary.best_support_evidence_id &&
                      claim.nli_summary.best_support_probability != null && (
                        <p>
                          Best support:{" "}
                          {Math.round(claim.nli_summary.best_support_probability * 100)}%
                          {" "}({claim.nli_summary.best_support_evidence_id})
                        </p>
                      )}
                    {claim.nli_summary.strongest_contradiction_evidence_id &&
                      claim.nli_summary.strongest_contradiction_probability != null && (
                        <p>
                          Strongest opposite:{" "}
                          {Math.round(claim.nli_summary.strongest_contradiction_probability * 100)}%
                          {" "}({claim.nli_summary.strongest_contradiction_evidence_id})
                        </p>
                      )}
                  </div>
                )}
                {Number(claim.duplicates_removed) > 0 && (
                  <p className="duplicates-hidden">
                    {claim.duplicates_removed} near-identical{" "}
                    {claim.duplicates_removed === 1 ? "passage" : "passages"} hidden
                  </p>
                )}
                {evidence.length > 0 && (
                  <div className="evidence-passages">
                    {evidence.map((item) => {
                      const matchPercent = Math.max(
                        0,
                        Math.min(100, Math.round(Number(item.score) * 100)),
                      );
                      const isClosestSupport =
                        claim.nli_summary?.best_support_evidence_id === item.evidence_id;
                      return (
                        <article className="evidence-passage" key={item.evidence_id}>
                          <div className="evidence-meta">
                            <strong>{item.doc_name}</strong>
                            <span>Page {item.page_number}</span>
                            {item.in_original_retrieval && (
                              <span className="original-source-badge">
                                also used to write the answer
                              </span>
                            )}
                            {isClosestSupport && (
                              <span className="closest-support-badge">
                                closest support
                              </span>
                            )}
                          </div>
                          <p>{item.text}</p>
                          <div
                            className="match-bar"
                            title="Shows how similar the passage is to the fact. Similarity alone does not prove the fact is true."
                            aria-label={`${matchPercent}% similarity`}
                          >
                            <span style={{ width: `${matchPercent}%` }} />
                          </div>
                          <small className="match-percent">{matchPercent}% match</small>
                          {item.nli && (
                            <div className="meaning-check">
                              <h4>Meaning check</h4>
                              {item.nli.key_premise && (
                                item.nli.key_premise.length <= 220 ? (
                                  <p className="key-premise">
                                    <strong>Key sentence checked:</strong>{" "}
                                    {item.nli.key_premise}
                                  </p>
                                ) : (
                                  <details className="key-premise">
                                    <summary>Key sentence checked</summary>
                                    <p>{item.nli.key_premise}</p>
                                  </details>
                                )
                              )}
                              {item.nli.max_contradiction != null &&
                                item.nli.max_contradiction > 0.5 &&
                                item.nli.max_contradiction_premise && (
                                  <p className="contradiction-premise">
                                    Another sentence may conflict with this fact. It could describe a different situation, so check it yourself:
                                    {" "}
                                    {item.nli.max_contradiction_premise}
                                  </p>
                                )}
                              {[
                                {
                                  label: "Passage supports the fact",
                                  value: item.nli.entailment,
                                },
                                {
                                  label: "Passage does not mention it",
                                  value: item.nli.neutral,
                                },
                                {
                                  label: "Passage says the opposite",
                                  value: item.nli.contradiction,
                                },
                              ].map((row) => (
                                <div className="meaning-row" key={row.label}>
                                  <div className="meaning-label">
                                    <span
                                      title="How likely a trained language model thinks this passage supports, ignores or contradicts the fact. 'Does not mention it' is not the same as 'says the opposite'."
                                    >
                                      {row.label}
                                    </span>
                                    <strong>{Math.round(row.value * 100)}%</strong>
                                  </div>
                                  <div
                                    className="meaning-bar"
                                    title="How likely a trained language model thinks this passage supports, ignores or contradicts the fact. 'Does not mention it' is not the same as 'says the opposite'."
                                  >
                                    <span style={{ width: `${Math.round(row.value * 100)}%` }} />
                                  </div>
                                </div>
                              ))}
                              {item.semantic_similarity != null && (
                                <div className="meaning-row">
                                  <div className="meaning-label">
                                    <span
                                      title="Similar wording does not prove the fact is true."
                                    >
                                      Wording similarity
                                    </span>
                                    <strong>{Math.round(item.semantic_similarity * 100)}%</strong>
                                  </div>
                                  <div
                                    className="meaning-bar similarity"
                                    title="Similar wording does not prove the fact is true."
                                  >
                                    <span
                                      style={{
                                        width: `${Math.max(
                                          0,
                                          Math.min(
                                            100,
                                            Math.round(item.semantic_similarity * 100),
                                          ),
                                        )}%`,
                                      }}
                                    />
                                  </div>
                                </div>
                              )}
                            </div>
                          )}
                        </article>
                      );
                    })}
                  </div>
                )}
              </details>
            );
          })}
        </div>
      )}
    </section>
  );
}

function AnswerMessage({ message }) {
  const evidenceEnabled =
    Array.isArray(message.claims) &&
    message.claims.some((claim) => Array.isArray(claim.evidence));

  return (
    <div className="answer-thread">
      <article className={`message answer${message.error ? " answer-error" : ""}`}>
        <div className="answer-meta">
          {message.modelName} <span aria-hidden="true">·</span>{" "}
          {message.latency.toFixed(2)}s
        </div>
        <div className="answer-text">{message.answer}</div>
        {message.sources.length > 0 && (
          <div className="sources" aria-label="Sources">
            {message.sources.map((source, index) => (
              <span className="source" key={`${source.chunk_id}-${index}`}>
                {source.doc_name} <span aria-hidden="true">·</span> p.{" "}
                {source.page_number} <span aria-hidden="true">·</span>{" "}
                {Number(source.score).toFixed(3)}
              </span>
            ))}
          </div>
        )}
      </article>

      {!message.error && (
        <section className="claims-card" aria-label="Claims found">
          <div className="claims-heading">
            <div>
              <p className="eyebrow">Claim decomposition</p>
              <h3>Separate facts found</h3>
            </div>
            {message.claimsLoading ? (
              <span className="claims-status">Checking…</span>
            ) : message.claims ? (
              <span className="claims-status">
                {message.claims.length} {message.claims.length === 1 ? "claim" : "claims"}
              </span>
            ) : null}
          </div>
          <p className="claims-explanation">
            The answer was split into separate facts so each one can be checked on its own.
          </p>
          {!message.claimsLoading &&
          !message.claimsError &&
          Array.isArray(message.ignoredReferences) &&
          message.ignoredReferences.length > 0 && (
            <p className="ignored-references">
              Ignored references (not facts):{" "}
              {message.ignoredReferences
                .map((reference) =>
                  String(reference).replace(/^[[(]\s*/, "").replace(/\s*[)\]]$/, ""),
                )
                .join(", ")}
            </p>
          )}
          {message.claimsLoading ? (
            <p className="claims-empty">Splitting the answer into claims…</p>
          ) : message.claimsError ? (
            <p className="claims-empty error-text">{message.claimsError}</p>
          ) : message.claims.length === 0 ? (
            <p className="claims-empty">No factual claims were found in this answer.</p>
          ) : (
            <>
              {message.claimMethod === "fallback" && (
                <p className="fallback-note">
                  A simpler sentence-splitting method was used.
                </p>
              )}
              <div className="claims-table-wrap">
                <table className="claims-table">
                  <thead>
                    <tr>
                      <th scope="col">ID</th>
                      <th scope="col">Separate fact</th>
                      <th scope="col">Sentence it came from</th>
                    </tr>
                  </thead>
                  <tbody>
                    {message.claims.map((claim) => (
                      <tr key={claim.claim_id}>
                        <td><span className="claim-id">{claim.claim_id}</span></td>
                        <td>{claim.text}</td>
                        <td>{claim.source_sentence}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </>
          )}
        </section>
      )}

      {!message.error && evidenceEnabled && (
        <EvidenceCard claims={message.claims} />
      )}

      {!message.error &&
        evidenceEnabled &&
        Array.isArray(message.claims) &&
        message.claims.some((claim) => claim.verdict) && (
          <FinalLabelCard
            claims={message.claims}
            summary={message.summary}
            report={message.report}
            onDownload={downloadReport}
          />
        )}

      {!message.error && evidenceEnabled && (
        <section
          className="coming-soon-card"
          aria-label="Meaning check status"
        >
          <span className="coming-soon-dot" aria-hidden="true" />
          <div>
            <h3>
              {message.meaningCheckDone
                ? `Meaning check complete${message.meaningLatency != null ? ` · ${Number(message.meaningLatency).toFixed(2)}s` : ""}`
                : "Meaning check and final label"}
            </h3>
            <p>
              {message.claims.some((claim) => claim.verdict)
                ? `Final label complete${message.labellingLatency != null ? ` · ${Number(message.labellingLatency).toFixed(2)}s` : ""}`
                : message.meaningCheckDone
                  ? "Final label: coming soon"
                  : "Coming soon"}
            </p>
          </div>
        </section>
      )}
    </div>
  );
}

export default function App() {
  const [apiStatus, setApiStatus] = useState("checking");
  const [documents, setDocuments] = useState([]);
  const [documentsLoading, setDocumentsLoading] = useState(true);
  const [documentsError, setDocumentsError] = useState("");
  const [uploadResults, setUploadResults] = useState([]);
  const [uploading, setUploading] = useState(false);
  const [deletingId, setDeletingId] = useState(null);
  const [messages, setMessages] = useState([]);
  const [question, setQuestion] = useState("");
  const [topK, setTopK] = useState("4");
  const [asking, setAsking] = useState(false);
  const [inputMode, setInputMode] = useState("ask");
  const fileInputRef = useRef(null);
  const messagesEndRef = useRef(null);
  const currentMessageId = useRef(0);

  async function checkHealth() {
    try {
      await requestJson("/health");
      setApiStatus("online");
    } catch {
      setApiStatus("offline");
    }
  }

  async function loadDocuments() {
    setDocumentsLoading(true);
    setDocumentsError("");
    try {
      const data = await requestJson("/documents");
      setDocuments(data.documents || []);
    } catch (error) {
      setDocumentsError(error.message || "Could not load documents.");
    } finally {
      setDocumentsLoading(false);
    }
  }

  useEffect(() => {
    void checkHealth();
    void loadDocuments();
  }, []);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  async function handleUpload(event) {
    const files = Array.from(event.target.files || []);
    if (files.length === 0) return;

    const formData = new FormData();
    files.forEach((file) => formData.append("files", file));
    setUploading(true);
    setUploadResults([]);

    try {
      const data = await requestJson("/upload", {
        method: "POST",
        body: formData,
      });
      setUploadResults(data.files || []);
      await loadDocuments();
    } catch (error) {
      setUploadResults([
        {
          filename: files.map((file) => file.name).join(", "),
          status: "error",
          error: error.message || "Upload failed.",
        },
      ]);
    } finally {
      setUploading(false);
      if (fileInputRef.current) fileInputRef.current.value = "";
    }
  }

  async function handleDelete(document) {
    if (!window.confirm(`Delete "${document.doc_name}" and rebuild the index?`)) {
      return;
    }

    setDeletingId(document.id);
    try {
      await requestJson(`/documents/${document.id}`, { method: "DELETE" });
      await loadDocuments();
    } catch (error) {
      window.alert(error.message || "Could not delete document.");
    } finally {
      setDeletingId(null);
    }
  }

  async function handleAsk(event) {
    event.preventDefault();
    const prompt = question.trim();
    if (!prompt || asking) return;

    setMessages((current) => [...current, { role: "user", text: prompt }]);
    setQuestion("");
    setAsking(true);
    try {
      let data;
      let decomposition;
      if (inputMode === "statement") {
        decomposition = await requestJson("/verify/text", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ answer: prompt, question: prompt }),
        });
        data = {
          answer: prompt,
          sources: [],
          model_name: "Text check",
          latency_seconds: 0,
        };
      } else {
        data = await requestJson("/ask", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            question: prompt,
            top_k: Number(topK) || null,
          }),
        });
      }
      const messageId = `${Date.now()}-${currentMessageId.current++}`;
      setMessages((current) => [
        ...current,
        {
          role: "assistant",
          id: messageId,
          answer: data.answer,
          sources: data.sources || [],
          modelName: data.model_name || "Unknown model",
          latency: Number(data.latency_seconds) || 0,
          error: false,
          claimsLoading: true,
          claims: [],
          claimsError: "",
          claimMethod: "llm",
          ignoredReferences: [],
        },
      ]);
      try {
        if (!decomposition) {
          decomposition = await requestJson("/decompose", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              answer: data.answer,
              original_chunk_ids: (data.sources || [])
                .map((source) => source.chunk_id)
                .filter(Boolean),
            }),
          });
        }
        setMessages((current) =>
          current.map((message) =>
            message.id === messageId
              ? {
                  ...message,
                  claimsLoading: false,
                  claims: decomposition.claims || [],
                  claimMethod: decomposition.method || "llm",
                  claimsError: "",
                  ignoredReferences: decomposition.ignored_references || [],
                  meaningCheckDone:
                    Array.isArray(decomposition.stages_completed) &&
                    decomposition.stages_completed.includes("meaning_check"),
                  meaningLatency:
                    decomposition.stage_latencies?.meaning_check ?? null,
                  labellingLatency:
                    decomposition.stage_latencies?.labelling ?? null,
                  summary: decomposition.summary,
                  report: decomposition,
                }
              : message,
          ),
        );
      } catch (decompositionError) {
        setMessages((current) =>
          current.map((message) =>
            message.id === messageId
              ? {
                  ...message,
                  claimsLoading: false,
                  claims: [],
                  claimsError:
                    decompositionError.message ||
                    "Claims could not be checked right now.",
                }
              : message,
          ),
        );
      }
    } catch (error) {
      setMessages((current) => [
        ...current,
        {
          role: "assistant",
          answer: error.message || "Could not answer the question.",
          sources: [],
          modelName: "Unavailable",
          latency: 0,
          error: true,
        },
      ]);
    } finally {
      setAsking(false);
    }
  }

  function handleQuestionKeyDown(event) {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      event.currentTarget.form?.requestSubmit();
    }
  }

  return (
    <main className="shell">
      <header className="header">
        <div className="brand">
          <div className="brand-mark" aria-hidden="true">R</div>
          <div>
            <p className="eyebrow">Document intelligence</p>
            <h1>Reliable RAG</h1>
          </div>
        </div>
        <StatusIndicator status={apiStatus} />
      </header>

      <section className="layout" aria-label="Document question answering">
        <aside className="panel documents-panel">
          <div className="panel-heading">
            <div>
              <p className="eyebrow">Library</p>
              <h2>Documents</h2>
            </div>
            <button
              className="icon-button"
              type="button"
              title="Refresh documents"
              aria-label="Refresh documents"
              onClick={() => void loadDocuments()}
              disabled={documentsLoading}
            >
              ↻
            </button>
          </div>

          <label className={`upload-area${uploading ? " uploading" : ""}`}>
            <input
              ref={fileInputRef}
              type="file"
              accept="application/pdf,.pdf"
              multiple
              disabled={uploading}
              onChange={handleUpload}
            />
            <span className="upload-icon">PDF</span>
            <strong>{uploading ? "Replacing documents…" : "Replace PDF documents"}</strong>
            <small>Choose PDFs; this replaces the current library</small>
          </label>

          {uploadResults.length > 0 && (
            <div className="upload-results" aria-live="polite">
              {uploadResults.map((result, index) => (
                <div
                  className={`upload-result${result.status === "error" ? " error" : ""}`}
                  key={`${result.filename}-${index}`}
                >
                  <strong>{result.filename}:</strong> {result.status}
                  {result.error && <span> — {result.error}</span>}
                </div>
              ))}
            </div>
          )}

          <div className="document-list" aria-live="polite">
            {documentsLoading ? (
              <p className="document-meta">Loading documents…</p>
            ) : documentsError ? (
              <p className="document-meta error-text">{documentsError}</p>
            ) : documents.length === 0 ? (
              <p className="document-meta">No documents uploaded yet.</p>
            ) : (
              documents.map((document) => (
                <DocumentItem
                  key={document.id}
                  document={document}
                  onDelete={handleDelete}
                  deleting={deletingId === document.id}
                />
              ))
            )}
          </div>
        </aside>

        <section className="panel chat-panel">
          <div className="panel-heading chat-heading">
            <div>
              <p className="eyebrow">Grounded answers</p>
              <h2>Ask a question</h2>
            </div>
            <label className="top-k">
              Sources
              <input
                type="number"
                min="1"
                max="20"
                value={topK}
                onChange={(event) => setTopK(event.target.value)}
                aria-label="Number of sources"
              />
            </label>
          </div>

          <div className="input-mode-row">
            <div className="mode-toggle" role="group" aria-label="Input mode">
              <button
                type="button"
                className={inputMode === "ask" ? "active" : ""}
                onClick={() => setInputMode("ask")}
              >
                Ask the system
              </button>
              <button
                type="button"
                className={inputMode === "statement" ? "active" : ""}
                onClick={() => setInputMode("statement")}
              >
                Check a statement
              </button>
            </div>
            {inputMode === "statement" && (
              <p>
                Paste or type any statement to see whether your documents back it up.
              </p>
            )}
          </div>

          <div className="chat-messages" aria-live="polite">
            {messages.length === 0 ? (
              <div className="empty-state">
                <div className="empty-icon" aria-hidden="true">?</div>
                <h3>Ask about your documents</h3>
                <p>Answers and source page references will appear here.</p>
              </div>
            ) : (
              messages.map((message, index) =>
                message.role === "user" ? (
                  <div className="message user" key={`user-${index}`}>
                    {message.text}
                  </div>
                ) : (
                  <AnswerMessage key={`answer-${index}`} message={message} />
                ),
              )
            )}
            {asking && (
              <div className="thinking" role="status">
                <span className="thinking-dot" />
                Searching your documents…
              </div>
            )}
            <div ref={messagesEndRef} />
          </div>

          <form className="question-form" onSubmit={handleAsk}>
            <textarea
              rows="2"
              placeholder="Ask a question about your PDFs…"
              value={question}
              onChange={(event) => setQuestion(event.target.value)}
              onKeyDown={handleQuestionKeyDown}
              aria-label="Your question"
              required
            />
            <button type="submit" disabled={asking || !question.trim()}>
              {asking ? "Thinking…" : <>Ask <span aria-hidden="true">→</span></>}
            </button>
          </form>
        </section>
      </section>
    </main>
  );
}