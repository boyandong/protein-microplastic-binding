import { useCallback, useEffect, useRef, useState } from "react";
import {
  Activity,
  FileSpreadsheet,
  Server,
  Sparkles,
  Upload,
} from "lucide-react";
import {
  exportUrl,
  fetchCatalog,
  fetchHealth,
  fetchJob,
  getApiBaseUrl,
  inspectTableColumns,
  isNativeAppRuntime,
  parsePastedText,
  parseUploadedFile,
  setApiBaseUrl,
  startRankingJob,
} from "./api";
import { DetailDrawer } from "./components/DetailDrawer";
import { DirectionGrid } from "./components/DirectionGrid";
import { RankingView } from "./components/RankingView";
import { SingleAnalyzeView } from "./components/SingleAnalyzeView";
import { TableConfirmPanel } from "./components/TableConfirmPanel";
import { Tooltip } from "./components/Tooltip";
import { UI_TEXT } from "./i18n";
import type {
  CatalogResponse,
  HealthResponse,
  JobResponse,
  Lang,
  ParsedTable,
  RankedRow,
} from "./types";

type TabId = "batch" | "single";

function initialLang(): Lang {
  try {
    const saved = localStorage.getItem("peptix_lang");
    if (saved === "en" || saved === "zh") return saved;
  } catch {
    // ignore storage restriction
  }
  return "zh";
}

export function App() {
  const [lang, setLang] = useState<Lang>(initialLang);
  const [tab, setTab] = useState<TabId>("batch");
  const [catalog, setCatalog] = useState<CatalogResponse | null>(null);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [bootError, setBootError] = useState("");

  // Global full-screen drag & upload state
  const [globalDragging, setGlobalDragging] = useState(false);
  const dragDepthRef = useRef(0);
  const [uploading, setUploading] = useState(false);
  const [parsed, setParsed] = useState<ParsedTable | null>(null);
  const [columnConfirmed, setColumnConfirmed] = useState(false);
  const [showPaste, setShowPaste] = useState(false);
  const [pasteText, setPasteText] = useState("");
  const [parseError, setParseError] = useState("");

  // Direction selection
  const [selectedModules, setSelectedModules] = useState<string[]>([]);

  // Batch ranking job state
  const [jobId, setJobId] = useState<string | null>(null);
  const [job, setJob] = useState<JobResponse | null>(null);
  const [jobError, setJobError] = useState("");
  const scrolledJobRef = useRef<string | null>(null);
  const resultsRef = useRef<HTMLDivElement>(null);

  // Result sorting & filtering
  const [sortBy, setSortBy] = useState<string>("");
  const [sortOrder, setSortOrder] = useState<"asc" | "desc">("desc");
  const [applicableOnly, setApplicableOnly] = useState(false);
  const [search, setSearch] = useState("");
  const [page, setPage] = useState(1);
  const [detailRow, setDetailRow] = useState<RankedRow | null>(null);
  const [scrolled, setScrolled] = useState(false);
  const [seedTransfer, setSeedTransfer] = useState<{
    sequence: string;
    targets?: string[];
    nonce: number;
  } | null>(null);

  const [serverModalOpen, setServerModalOpen] = useState(false);
  const [serverUrlInput, setServerUrlInput] = useState(() => getApiBaseUrl());
  const [serverSaving, setServerSaving] = useState(false);
  const [serverSaveError, setServerSaveError] = useState("");
  const nativeApp = isNativeAppRuntime();

  const fileInputRef = useRef<HTMLInputElement>(null);
  const t = UI_TEXT[lang];

  const loadBackend = useCallback(async () => {
    setBootError("");
    try {
      const [cat, hl] = await Promise.all([fetchCatalog(), fetchHealth()]);
      setCatalog(cat);
      setHealth(hl);
      setSelectedModules((prev) => (prev.length ? prev : cat.directions.map((d) => d.id)));
      return true;
    } catch (err) {
      setBootError(err instanceof Error ? err.message : "Failed to connect to Peptix");
      return false;
    }
  }, []);

  useEffect(() => {
    const onScroll = () => setScrolled(window.scrollY > 8);
    onScroll();
    window.addEventListener("scroll", onScroll, { passive: true });
    return () => window.removeEventListener("scroll", onScroll);
  }, []);

  useEffect(() => {
    document.title = t.docTitle;
    document.documentElement.lang = lang === "en" ? "en" : "zh-CN";
    try {
      localStorage.setItem("peptix_lang", lang);
    } catch {
      // ignore
    }
  }, [lang, t.docTitle]);

  useEffect(() => {
    void loadBackend();
  }, [loadBackend]);

  const handleFile = useCallback(async (file: File, opts?: { sheet_name?: string }) => {
    setTab("batch");
    setParseError("");
    setJobError("");
    setUploading(true);
    try {
      const table = await parseUploadedFile(file, {
        ...opts,
        useDeepSeek: true,
      });
      setParsed(table);
      setColumnConfirmed(false);
      setShowPaste(false);
    } catch (err) {
      setParseError(err instanceof Error ? err.message : "Parse error");
    } finally {
      setUploading(false);
    }
  }, []);

  // Full-screen drag & drop listeners
  useEffect(() => {
    const hasFiles = (e: DragEvent) =>
      Boolean(e.dataTransfer?.types && Array.from(e.dataTransfer.types).includes("Files"));

    const onDragEnter = (e: DragEvent) => {
      if (!hasFiles(e)) return;
      e.preventDefault();
      dragDepthRef.current += 1;
      setGlobalDragging(true);
    };

    const onDragOver = (e: DragEvent) => {
      if (!hasFiles(e)) return;
      e.preventDefault();
      if (e.dataTransfer) e.dataTransfer.dropEffect = "copy";
    };

    const onDragLeave = (e: DragEvent) => {
      if (!hasFiles(e)) return;
      e.preventDefault();
      dragDepthRef.current = Math.max(0, dragDepthRef.current - 1);
      if (dragDepthRef.current === 0) {
        setGlobalDragging(false);
      }
    };

    const onDrop = (e: DragEvent) => {
      if (!hasFiles(e)) return;
      e.preventDefault();
      dragDepthRef.current = 0;
      setGlobalDragging(false);
      const file = e.dataTransfer?.files?.[0];
      if (file) handleFile(file);
    };

    window.addEventListener("dragenter", onDragEnter);
    window.addEventListener("dragover", onDragOver);
    window.addEventListener("dragleave", onDragLeave);
    window.addEventListener("drop", onDrop);
    return () => {
      window.removeEventListener("dragenter", onDragEnter);
      window.removeEventListener("dragover", onDragOver);
      window.removeEventListener("dragleave", onDragLeave);
      window.removeEventListener("drop", onDrop);
    };
  }, [handleFile]);

  useEffect(() => {
    if (!jobId) return;
    let active = true;
    let timer: number | undefined;

    const poll = async () => {
      try {
        const res = await fetchJob(jobId, {
          sort_by: sortBy || undefined,
          sort_order: sortBy ? sortOrder : undefined,
          applicable_only: applicableOnly,
          search,
          page,
          page_size: 100,
        });
        if (!active) return;
        setJob(res);
        if (res.status === "completed" && res.result) {
          if (!sortBy) {
            setSortBy(res.result.sort_by);
            setSortOrder(res.result.sort_order);
          }
          if (scrolledJobRef.current !== jobId) {
            scrolledJobRef.current = jobId;
            window.requestAnimationFrame(() => {
              resultsRef.current?.scrollIntoView({ behavior: "smooth", block: "start" });
            });
          }
        } else if (res.status === "failed") {
          setJobError(res.error || "Ranking failed");
        } else {
          timer = window.setTimeout(poll, 280);
        }
      } catch (err) {
        if (active) {
          setJobError(err instanceof Error ? err.message : "Failed to fetch job");
        }
      }
    };

    poll();
    return () => {
      active = false;
      if (timer) window.clearTimeout(timer);
    };
  }, [jobId, sortBy, sortOrder, applicableOnly, search, page]);

  const handleInspectUpdate = async (opts: {
    sheet_name?: string;
    header_row?: number;
    sequence_col?: string;
    id_col?: string;
  }) => {
    if (!parsed) return;
    setParseError("");
    try {
      const updated = await inspectTableColumns(parsed.table_id, opts);
      setParsed(updated);
      if (
        opts.sheet_name !== undefined ||
        opts.header_row !== undefined ||
        opts.sequence_col !== undefined
      ) {
        setColumnConfirmed(false);
      }
    } catch (err) {
      setParseError(err instanceof Error ? err.message : "Inspect error");
    }
  };

  const handlePasteSubmit = async () => {
    setParseError("");
    try {
      const table = await parsePastedText(pasteText);
      setParsed(table);
      setColumnConfirmed(table.unique_valid_sequences > 0);
      setShowPaste(false);
    } catch (err) {
      setParseError(err instanceof Error ? err.message : "Parse error");
    }
  };

  const toggleModule = (id: string) => {
    setSelectedModules((prev) =>
      prev.includes(id) ? prev.filter((item) => item !== id) : [...prev, id]
    );
  };

  const encoderOk = Boolean(health?.encoder_configured);
  const runnableSelected = selectedModules.filter((id) => {
    if (!encoderOk) return false;
    if (!parsed?.module_compatibility) return true;
    return parsed.module_compatibility[id]?.runnable ?? true;
  });

  const isRunning = job?.status === "running" || job?.status === "queued";
  const hasResult = job?.status === "completed" && job.result !== null;
  const maxBatchLimit = health?.max_batch_sequences || 0;

  let runDisabledReason = "";
  if (!isRunning) {
    if (!encoderOk) {
      runDisabledReason = t.reasonNoEncoder;
    } else if (!parsed) {
      runDisabledReason = t.reasonNoFile;
    } else if (parsed.unique_valid_sequences === 0) {
      runDisabledReason = t.reasonNoValidSeqs(parsed.sequence_col);
    } else if (maxBatchLimit > 0 && parsed.unique_valid_sequences > maxBatchLimit) {
      runDisabledReason = t.reasonBatchLimit(parsed.unique_valid_sequences, maxBatchLimit);
    } else if (!columnConfirmed) {
      runDisabledReason = t.reasonNeedConfirm;
    } else if (selectedModules.length === 0) {
      runDisabledReason = t.reasonNoModuleSelected;
    } else if (runnableSelected.length === 0) {
      runDisabledReason = t.reasonNoRunnableModule;
    }
  }

  const handleStartJob = async () => {
    if (!parsed || !parsed.table_id || runDisabledReason || isRunning) return;
    setJobError("");
    setSortBy("");
    setPage(1);
    setDetailRow(null);
    try {
      const res = await startRankingJob({
        table_id: parsed.table_id,
        modules: runnableSelected,
        sequence_col: parsed.sequence_col,
        id_col: parsed.id_col,
        extraction_mode: parsed.extraction_mode,
      });
      setJobId(res.job_id);
      setJob({
        job_id: res.job_id,
        status: "running",
        stage: "preparing",
        completed: 0,
        total: parsed.unique_valid_sequences,
        percent: 2,
        error: null,
        result: null,
      });
    } catch (err) {
      setJobError(err instanceof Error ? err.message : "Job start error");
    }
  };

  const handleSendToOptimize = (sequence: string, targets?: string[]) => {
    if (!sequence) return;
    setDetailRow(null);
    setSeedTransfer({
      sequence,
      targets: targets && targets.length > 0 ? targets : selectedModules,
      nonce: Date.now(),
    });
    setTab("single");
    window.scrollTo({ top: 0, behavior: "smooth" });
  };

  return (
    <>
      <input
        ref={fileInputRef}
        type="file"
        accept=".xlsx,.xlsm,.csv,.tsv,.fasta,.fa,.pep,.txt"
        hidden
        onChange={(e) => {
          const file = e.target.files?.[0];
          if (file) handleFile(file);
          e.target.value = "";
        }}
      />

      {globalDragging && (
        <div className="fullscreen-drop-overlay" aria-live="polite">
          <div className="fullscreen-drop-frame">
            <div className="fullscreen-drop-icon">
              <Upload size={28} />
            </div>
            <div className="fullscreen-drop-title">{t.dropOverlayTitle}</div>
            <div className="fullscreen-drop-sub mono">{t.dropOverlaySub}</div>
          </div>
        </div>
      )}

      <header className={`topbar${scrolled ? " scrolled" : ""}`}>
        <div className="topbar-inner">
          <div className="brand">
            <img src="/icon.svg" alt="Peptix" />
            <span>Peptix</span>
          </div>

          <div className="segmented desktop-seg" role="tablist" aria-label="Navigation">
            <button
              type="button"
              role="tab"
              aria-selected={tab === "batch"}
              className={`seg-btn${tab === "batch" ? " active" : ""}`}
              onClick={() => setTab("batch")}
            >
              {t.tabBatch}
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={tab === "single"}
              className={`seg-btn${tab === "single" ? " active" : ""}`}
              onClick={() => setTab("single")}
            >
              {t.tabSingle}
            </button>
          </div>

          <div className="top-actions">
            <div className="lang-switch" role="group" aria-label="Language">
              <button
                type="button"
                className={`lang-btn${lang === "zh" ? " active" : ""}`}
                onClick={() => setLang("zh")}
              >
                中
              </button>
              <button
                type="button"
                className={`lang-btn${lang === "en" ? " active" : ""}`}
                onClick={() => setLang("en")}
              >
                EN
              </button>
            </div>
            {(nativeApp || Boolean(bootError)) && (
              <button
                type="button"
                className="status-pill clickable-pill"
                onClick={() => {
                  setServerUrlInput(getApiBaseUrl());
                  setServerSaveError("");
                  setServerModalOpen(true);
                }}
              >
                <span className={`status-dot${catalog && encoderOk ? " ready" : ""}`} />
                <Server size={12} />
                <span className="status-text">{t.serverBtn}</span>
              </button>
            )}
            {!encoderOk && !bootError && (
              <div className="status-pill" title={t.modelMissing}>
                <span className="status-dot" />
                <span className="status-text">{t.modelMissing}</span>
              </div>
            )}
          </div>
        </div>
      </header>

      <main className="page">
        {bootError && (
          <div className="alert-error" style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 10, flexWrap: "wrap" }}>
            <span>{bootError}</span>
            <button
              type="button"
              className="btn-secondary"
              onClick={() => {
                setServerUrlInput(getApiBaseUrl());
                setServerSaveError("");
                setServerModalOpen(true);
              }}
            >
              <Server size={13} /> {t.serverBtn}
            </button>
          </div>
        )}

        {tab === "batch" && catalog && (
          <>
            <section className="card">
              <div className="card-head">
                <h1 className="card-title">{t.importTitle}</h1>
                <div className="toolbar-group">
                  {(!parsed || showPaste) && (
                    <button
                      type="button"
                      className="btn-secondary"
                      onClick={() => setShowPaste((v) => !v)}
                    >
                      {showPaste ? t.backUpload : t.pasteAction}
                    </button>
                  )}
                </div>
              </div>

              {showPaste ? (
                <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
                  <textarea
                    className="textarea mono"
                    value={pasteText}
                    onChange={(e) => setPasteText(e.target.value)}
                    placeholder={t.pastePlaceholder}
                  />
                  <div style={{ display: "flex", justifyContent: "flex-end", gap: 8 }}>
                    <button
                      type="button"
                      className="btn-primary"
                      onClick={handlePasteSubmit}
                      disabled={!pasteText.trim()}
                    >
                      {t.parseSeqBtn}
                    </button>
                  </div>
                </div>
              ) : uploading ? (
                <div className="upload-busy">
                  <Sparkles size={18} className="spin-soft" color="var(--blue)" />
                  <span>{t.uploading}</span>
                </div>
              ) : parsed ? (
                <TableConfirmPanel
                  lang={lang}
                  parsed={parsed}
                  confirmed={columnConfirmed}
                  onConfirmToggle={() => setColumnConfirmed((v) => !v)}
                  onInspect={handleInspectUpdate}
                  onReplaceFile={() => fileInputRef.current?.click()}
                  onShowPaste={() => setShowPaste(true)}
                />
              ) : (
                <button
                  type="button"
                  className="upload-hero"
                  onClick={() => fileInputRef.current?.click()}
                >
                  <div className="upload-hero-icon">
                    <Upload size={20} />
                  </div>
                  <div className="upload-hero-text">{t.dropIdle}</div>
                  <span className="upload-hero-formats mono">.xlsx · .csv · .tsv · .fasta</span>
                </button>
              )}

              {parseError && <div className="alert-error" style={{ marginTop: 12 }}>{parseError}</div>}
            </section>

            <section className="card">
              <DirectionGrid
                lang={lang}
                directions={catalog.directions}
                selected={selectedModules}
                compatibility={parsed?.module_compatibility}
                encoderConfigured={encoderOk}
                hasTable={Boolean(parsed)}
                onToggle={toggleModule}
                onSelectAll={() =>
                  setSelectedModules(
                    catalog.directions
                      .filter((d) => !parsed?.module_compatibility || parsed.module_compatibility[d.id]?.runnable)
                      .map((d) => d.id)
                  )
                }
                onClear={() => setSelectedModules([])}
              />

              <div className="run-bar">
                {isRunning && job ? (
                  <div className="progress-wrap">
                    <div style={{ display: "flex", justifyContent: "space-between", fontSize: 12 }}>
                      <span>
                        {job.status === "queued"
                          ? t.queuedProgress(job.queue_position)
                          : job.stage === "encoding"
                            ? t.encodingProgress(job.completed, job.total)
                            : job.stage === "scoring"
                              ? t.scoringProgress(job.completed, job.total)
                              : t.preparingProgress}
                      </span>
                      <span className="mono">{job.percent}%</span>
                    </div>
                    <div className="progress-track">
                      <div className="progress-fill" style={{ width: `${job.percent}%` }} />
                    </div>
                  </div>
                ) : (
                  <div className="card-sub">
                    {parsed && columnConfirmed && runnableSelected.length > 0
                      ? t.readySummary(parsed.unique_valid_sequences, runnableSelected.length)
                      : ""}
                  </div>
                )}

                <Tooltip content={runDisabledReason}>
                  <button
                    type="button"
                    className="btn-primary"
                    disabled={isRunning || Boolean(runDisabledReason)}
                    onClick={handleStartJob}
                  >
                    {isRunning ? t.sortingNow : t.startSort}
                  </button>
                </Tooltip>
              </div>

              {jobError && <div className="alert-error" style={{ marginTop: 12 }}>{jobError}</div>}
            </section>

            {hasResult && jobId && job.result && (
              <div ref={resultsRef} className="results-anchor">
                <RankingView
                  lang={lang}
                  jobId={jobId}
                  result={job.result}
                  sortBy={sortBy || job.result.sort_by}
                  sortOrder={sortOrder}
                  applicableOnly={applicableOnly}
                  search={search}
                  onSortChange={(nextKey, nextOrder) => {
                    setSortBy(nextKey);
                    setSortOrder(nextOrder);
                    setPage(1);
                  }}
                  onToggleApplicable={() => {
                    setApplicableOnly((v) => !v);
                    setPage(1);
                  }}
                  onSearchChange={(val) => {
                    setSearch(val);
                    setPage(1);
                  }}
                  onPageChange={setPage}
                  onSelectRow={setDetailRow}
                  onOptimizeRow={(row) => handleSendToOptimize(row.sequence, job.result?.selected_modules)}
                  exportHrefXlsx={exportUrl(jobId, "xlsx", {
                    sort_by: sortBy || job.result.sort_by,
                    sort_order: sortOrder,
                    applicable_only: applicableOnly,
                    search,
                    lang,
                  })}
                  exportHrefCsv={exportUrl(jobId, "csv", {
                    sort_by: sortBy || job.result.sort_by,
                    sort_order: sortOrder,
                    applicable_only: applicableOnly,
                    search,
                    lang,
                  })}
                />
              </div>
            )}
          </>
        )}

        {tab === "single" && catalog && (
          <SingleAnalyzeView
            lang={lang}
            directions={catalog.directions}
            encoderConfigured={encoderOk}
            seedTransfer={seedTransfer}
          />
        )}
      </main>

      <nav className="mobile-tabbar" aria-label="Mobile Navigation">
        <button
          type="button"
          className={`mobile-tab-btn${tab === "batch" ? " active" : ""}`}
          onClick={() => setTab("batch")}
        >
          <FileSpreadsheet size={18} />
          <span>{t.tabBatch}</span>
        </button>
        <button
          type="button"
          className={`mobile-tab-btn${tab === "single" ? " active" : ""}`}
          onClick={() => setTab("single")}
        >
          <Activity size={18} />
          <span>{t.tabSingle}</span>
        </button>
      </nav>

      <DetailDrawer
        lang={lang}
        row={detailRow}
        columns={job?.result?.endpoint_columns || []}
        onClose={() => setDetailRow(null)}
        onOptimize={(seq) => handleSendToOptimize(seq, job?.result?.selected_modules)}
      />

      {serverModalOpen && (
        <div
          className="modal-backdrop"
          role="dialog"
          aria-modal="true"
          onClick={() => setServerModalOpen(false)}
        >
          <div className="modal-panel" onClick={(e) => e.stopPropagation()}>
            <div className="card-head" style={{ marginBottom: 8 }}>
              <h3 className="card-title">{t.serverModalTitle}</h3>
            </div>
            <p className="card-sub" style={{ marginTop: 0, lineHeight: 1.55 }}>
              {t.serverModalDesc}
            </p>
            <div className="modal-fields" style={{ marginTop: 12 }}>
              <div className="field-group">
                <label className="field-label" htmlFor="server-url-input">
                  {t.serverUrlLabel}
                </label>
                <input
                  id="server-url-input"
                  className="input mono"
                  value={serverUrlInput}
                  onChange={(e) => setServerUrlInput(e.target.value)}
                  placeholder={t.serverUrlPlaceholder}
                  spellCheck={false}
                />
              </div>
              {serverSaveError && <div className="alert-error">{serverSaveError}</div>}
            </div>
            <div className="modal-actions">
              <button
                type="button"
                className="btn-ghost"
                onClick={() => {
                  setApiBaseUrl("");
                  setServerUrlInput("");
                  setServerSaveError("");
                  setServerModalOpen(false);
                  void loadBackend();
                }}
              >
                {t.serverResetBtn}
              </button>
              <div className="toolbar-group">
                <button
                  type="button"
                  className="btn-secondary"
                  onClick={() => setServerModalOpen(false)}
                >
                  {t.serverCloseBtn}
                </button>
                <button
                  type="button"
                  className="btn-primary"
                  disabled={serverSaving}
                  onClick={async () => {
                    setServerSaveError("");
                    setServerSaving(true);
                    const prev = getApiBaseUrl();
                    setApiBaseUrl(serverUrlInput);
                    const ok = await loadBackend();
                    setServerSaving(false);
                    if (ok) {
                      setServerModalOpen(false);
                    } else {
                      setApiBaseUrl(prev);
                      setServerSaveError("连接失败，请确认 URL 可访问且服务端已带 --public 启动。");
                    }
                  }}
                >
                  {serverSaving ? t.runningBtn : t.serverSaveBtn}
                </button>
              </div>
            </div>
          </div>
        </div>
      )}
    </>
  );
}
export default App;
