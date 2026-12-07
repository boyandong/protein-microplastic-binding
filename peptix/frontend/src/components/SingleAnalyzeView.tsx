import { useEffect, useMemo, useRef, useState } from "react";
import {
  ArrowDown,
  ArrowRight,
  ArrowUp,
  Ban,
  Check,
  ChevronLeft,
  ChevronRight,
  Copy,
  Download,
  RotateCcw,
  Search,
  Sparkles,
  X,
} from "lucide-react";
import {
  analyzeSingleSequence,
  cancelJob,
  exportUrl,
  fetchJob,
  previewOptimize,
  startOptimizeJob,
} from "../api";
import { UI_TEXT } from "../i18n";
import type {
  DirectionMeta,
  EndpointColumn,
  JobResponse,
  Lang,
  OptimizeMode,
  OptimizePreviewResponse,
  RankedRow,
} from "../types";
import { DetailDrawer } from "./DetailDrawer";
import { Tooltip } from "./Tooltip";

const HYDROPHOBIC = new Set(["A", "V", "I", "L", "M", "F", "W", "Y"]);
const POS = new Set(["K", "R"]);
const NEG = new Set(["D", "E"]);
const CANONICAL_RE = /^[ACDEFGHIKLMNPQRSTVWY]+$/;
const ALL_MODES: OptimizeMode[] = ["sub1", "indel1", "indel1_sub1"];

interface Props {
  lang: Lang;
  directions: DirectionMeta[];
  encoderConfigured: boolean;
  seedTransfer?: { sequence: string; targets?: string[]; nonce: number } | null;
}

function formatEditLabel(row: RankedRow, lang: Lang): string {
  const ops = row.edit_ops;
  if (!ops || !ops.length) return row.edit_label || row.display_id;
  return ops
    .map((op) => {
      if (op.op === "sub") return `${op.from}${op.pos}${op.to}`;
      if (op.op === "del") return `-${op.from}${op.pos}`;
      if (op.gap === 0) return lang === "en" ? `+${op.to}@N` : `N端+${op.to}`;
      return lang === "en" ? `+${op.to}@${op.gap}` : `${op.gap}后+${op.to}`;
    })
    .join(" · ");
}

function editBadgeClass(kind?: string): string {
  if (!kind) return "sub";
  if (kind === "ins" || kind === "ins_sub") return "ins";
  if (kind === "del" || kind === "del_sub") return "del";
  return "sub";
}

function SequenceDiff({ row }: { row: RankedRow }) {
  const hiSet = new Set(row.highlight_indices || []);
  const ops = row.edit_ops || [];
  const insPos = new Set<number>();
  const subPos = new Set<number>();
  if (ops.length === 1 && ops[0].op === "ins" && ops[0].gap !== undefined) {
    insPos.add(ops[0].gap);
  } else if (ops.length === 2 && ops[0].op === "ins" && ops[0].gap !== undefined) {
    insPos.add(ops[0].gap);
    for (const idx of hiSet) {
      if (idx !== ops[0].gap) subPos.add(idx);
    }
  } else {
    for (const idx of hiSet) subPos.add(idx);
  }

  const delGap = row.del_marker_index;
  const chars = row.sequence.split("");

  return (
    <span className="seq-diff mono" title={row.sequence}>
      {chars.map((ch, idx) => {
        const cls = insPos.has(idx) ? "diff-ins" : subPos.has(idx) ? "diff-sub" : "";
        return (
          <span key={idx} className="diff-unit">
            {delGap === idx && <span className="diff-del-notch" aria-hidden="true" />}
            {cls ? <mark className={cls}>{ch}</mark> : ch}
          </span>
        );
      })}
      {delGap === chars.length && <span className="diff-del-notch" aria-hidden="true" />}
    </span>
  );
}

function formatDelta(delta: number, favorableDelta: number): { text: string; cls: string } {
  const sign = delta >= 0 ? "+" : "";
  const text = `${sign}${delta.toFixed(4)}`;
  if (favorableDelta > 1e-6) return { text, cls: "delta-good" };
  if (favorableDelta < -1e-6) return { text, cls: "delta-bad" };
  return { text, cls: "delta-flat" };
}

export function SingleAnalyzeView({ lang, directions, encoderConfigured, seedTransfer }: Props) {
  const t = UI_TEXT[lang];
  const [sequence, setSequence] = useState("AEKLLYYKAWKL");
  const [seedHistory, setSeedHistory] = useState<string[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [row, setRow] = useState<RankedRow | null>(null);
  const [columns, setColumns] = useState<EndpointColumn[]>([]);

  // Local exhaustive optimization state (multi-select targets & edit scopes)
  const [optTargets, setOptTargets] = useState<string[]>(["F01"]);
  const [optModes, setOptModes] = useState<OptimizeMode[]>(["sub1"]);
  const [preview, setPreview] = useState<OptimizePreviewResponse | null>(null);
  const [previewLoading, setPreviewLoading] = useState(false);
  const [optJobId, setOptJobId] = useState<string | null>(null);
  const [optJob, setOptJob] = useState<JobResponse | null>(null);
  const [optError, setOptError] = useState("");
  const [optNotice, setOptNotice] = useState("");

  // Optimization leaderboard sorting/filtering
  const [sortBy, setSortBy] = useState("");
  const [sortOrder, setSortOrder] = useState<"asc" | "desc">("desc");
  const [improvedOnly, setImprovedOnly] = useState(false);
  const [editKind, setEditKind] = useState("");
  const [search, setSearch] = useState("");
  const [page, setPage] = useState(1);
  const [copiedSeq, setCopiedSeq] = useState<string | null>(null);
  const [detailRow, setDetailRow] = useState<RankedRow | null>(null);

  const seedInputRef = useRef<HTMLDivElement>(null);
  const optStudioRef = useRef<HTMLDivElement>(null);
  const optResultsRef = useRef<HTMLDivElement>(null);
  const scrolledOptJobRef = useRef<string | null>(null);

  const cleaned = sequence.replace(/\s+/g, "").toUpperCase();
  const isSeqValid = Boolean(cleaned) && cleaned.length <= 1022 && CANONICAL_RE.test(cleaned);

  const runBaselineEvaluation = async (seq: string) => {
    if (!encoderConfigured || !seq || seq.length > 1022 || !CANONICAL_RE.test(seq)) return;
    setError("");
    setLoading(true);
    try {
      const res = await analyzeSingleSequence({
        sequence: seq,
        modules: directions.map((d) => d.id),
      });
      setRow(res.row);
      setColumns(res.endpoint_columns);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Error");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    if (!seedTransfer?.sequence) return;
    const cleanNext = seedTransfer.sequence.replace(/\s+/g, "").toUpperCase();
    if (!cleanNext) return;
    setSequence(cleanNext);
    setSeedHistory([cleanNext]);
    if (seedTransfer.targets && seedTransfer.targets.length > 0) {
      setOptTargets(seedTransfer.targets);
    }
    setRow(null);
    setOptError("");
    setOptNotice("");
    void runBaselineEvaluation(cleanNext);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [seedTransfer?.nonce]);

  let disabledReason = "";
  if (!encoderConfigured) {
    disabledReason = t.reasonNoEncoder;
  } else if (!cleaned) {
    disabledReason = t.singlePlaceholder;
  } else if (!isSeqValid) {
    disabledReason =
      lang === "en"
        ? "Sequence must contain only 20 canonical amino acids (1–1022 aa)."
        : "序列须为 1–1022 个标准 20 种氨基酸字母。";
  }

  // Live preview of variant counts and domain eligibility whenever seed or targets change
  useEffect(() => {
    if (!isSeqValid) {
      setPreview(null);
      setPreviewLoading(false);
      return;
    }
    let active = true;
    setPreviewLoading(true);
    const timer = window.setTimeout(async () => {
      try {
        const res = await previewOptimize({ sequence: cleaned, modules: optTargets });
        if (!active) return;
        setPreview(res);
      } catch {
        if (active) setPreview(null);
      } finally {
        if (active) setPreviewLoading(false);
      }
    }, 160);
    return () => {
      active = false;
      window.clearTimeout(timer);
    };
  }, [cleaned, isSeqValid, optTargets]);

  // Poll optimization job
  useEffect(() => {
    if (!optJobId) return;
    let active = true;
    let timer: number | undefined;

    const poll = async () => {
      try {
        const res = await fetchJob(optJobId, {
          sort_by: sortBy || undefined,
          sort_order: sortBy ? sortOrder : undefined,
          improved_only: improvedOnly,
          edit_kind: editKind || undefined,
          search,
          page,
          page_size: 100,
        });
        if (!active) return;
        setOptJob(res);
        if (res.status === "completed" && res.result) {
          if (!sortBy) {
            setSortBy(res.result.sort_by);
            setSortOrder(res.result.sort_order);
          }
          if (scrolledOptJobRef.current !== optJobId) {
            scrolledOptJobRef.current = optJobId;
            window.requestAnimationFrame(() => {
              optResultsRef.current?.scrollIntoView({ behavior: "smooth", block: "start" });
            });
          }
        } else if (res.status === "failed") {
          setOptError(res.error || "Optimization failed");
        } else if (res.status === "cancelled") {
          setOptNotice(t.optCancelledNotice);
        } else {
          timer = window.setTimeout(poll, 280);
        }
      } catch (err) {
        if (active) {
          setOptError(err instanceof Error ? err.message : "Failed to fetch optimization job");
        }
      }
    };

    poll();
    return () => {
      active = false;
      if (timer) window.clearTimeout(timer);
    };
  }, [optJobId, sortBy, sortOrder, improvedOnly, editKind, search, page, t.optCancelledNotice]);

  const handleAnalyze = async (e: React.FormEvent) => {
    e.preventDefault();
    setError("");
    if (disabledReason) {
      setError(disabledReason);
      return;
    }
    setLoading(true);
    try {
      const res = await analyzeSingleSequence({
        sequence: cleaned,
        modules: directions.map((d) => d.id),
      });
      setRow(res.row);
      setColumns(res.endpoint_columns);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Error");
    } finally {
      setLoading(false);
    }
  };

  const seedMetrics = useMemo(() => {
    if (!cleaned) return null;
    const chars = cleaned.split("");
    const hydro = chars.filter((a) => HYDROPHOBIC.has(a)).length;
    const charge = chars.filter((a) => POS.has(a)).length - chars.filter((a) => NEG.has(a)).length;
    return {
      len: chars.length,
      hydroPct: Math.round((hydro / chars.length) * 100),
      charge,
    };
  }, [cleaned]);

  const runnableTargets = useMemo(() => {
    if (!preview) return optTargets;
    return optTargets.filter((id) => preview.module_compatibility[id]?.runnable ?? true);
  }, [optTargets, preview]);

  const availableModes = useMemo(() => {
    if (!preview) return ALL_MODES;
    return ALL_MODES.filter((m) => preview.modes[m]?.runnable);
  }, [preview]);

  const runnableModes = useMemo(() => {
    if (!preview) return optModes;
    return optModes.filter((m) => preview.modes[m]?.runnable);
  }, [optModes, preview]);

  const combinedStats = useMemo(() => {
    if (!isSeqValid || !preview || previewLoading) return { count: 0, seconds: 0 };
    let total = 0;
    for (const m of runnableModes) {
      total += preview.modes[m]?.variant_count ?? 0;
    }
    return {
      count: total,
      seconds: total > 0 ? Math.max(1, Math.ceil(total / 310)) : 0,
    };
  }, [isSeqValid, preview, previewLoading, runnableModes]);

  const maxVariants = preview?.max_variants ?? 120000;
  const optRunning = optJob?.status === "running" || optJob?.status === "queued";

  let optDisabledReason = "";
  if (!optRunning) {
    if (disabledReason) {
      optDisabledReason = disabledReason;
    } else if (previewLoading) {
      optDisabledReason = t.optPreviewLoading;
    } else if (runnableTargets.length === 0) {
      optDisabledReason = t.optNoTargetReason;
    } else if (runnableModes.length === 0) {
      optDisabledReason = t.optNoModeReason;
    } else if (combinedStats.count > maxVariants) {
      optDisabledReason = t.optExceededCapReason(combinedStats.count, maxVariants);
    } else if (combinedStats.count === 0) {
      optDisabledReason = t.optModeUnavailableReason;
    }
  }

  const handleStartOptimize = async () => {
    if (optDisabledReason || optRunning || !isSeqValid || runnableModes.length === 0) return;
    setOptError("");
    setOptNotice("");
    setOptJobId(null);
    setOptJob(null);
    setSortBy("");
    setSortOrder("desc");
    setPage(1);
    setEditKind("");
    setImprovedOnly(false);
    setDetailRow(null);
    try {
      const res = await startOptimizeJob({
        sequence: cleaned,
        modes: runnableModes,
        modules: runnableTargets,
      });
      setOptJobId(res.job_id);
      setOptJob({
        job_id: res.job_id,
        status: "running",
        stage: "preparing",
        completed: 0,
        total: res.variant_count,
        percent: 2,
        error: null,
        result: null,
      });
    } catch (err) {
      setOptError(err instanceof Error ? err.message : "Optimization start failed");
    }
  };

  const handleCancelOptimize = async () => {
    if (!optJobId || !optRunning) return;
    try {
      await cancelJob(optJobId);
    } catch {
      // ignore
    }
  };

  const handleAdoptSeed = async (nextSeq: string) => {
    const cleanNext = nextSeq.replace(/\s+/g, "").toUpperCase();
    if (!cleanNext) return;
    setSeedHistory((prev) => {
      const base = prev.length > 0 ? prev : cleaned ? [cleaned] : [];
      if (base[base.length - 1] === cleanNext) return base;
      return [...base.slice(-5), cleanNext];
    });
    setSequence(cleanNext);
    setRow(null);
    setError("");
    setOptNotice("");
    seedInputRef.current?.scrollIntoView({ behavior: "smooth", block: "start" });
    await runBaselineEvaluation(cleanNext);
  };

  const handleCopy = async (seq: string) => {
    try {
      await navigator.clipboard.writeText(seq);
      setCopiedSeq(seq);
      window.setTimeout(() => setCopiedSeq(null), 1400);
    } catch {
      // clipboard blocked
    }
  };

  const optResult = optJob?.status === "completed" ? optJob.result : null;
  const optCols = optResult?.endpoint_columns || [];
  const effectiveSortBy = optCols.length <= 1 ? optCols[0]?.key || "" : sortBy || optResult?.sort_by || "composite";
  const activeCol = optCols.find((c) => c.key === effectiveSortBy) || optCols[0];
  const primaryKey =
    optCols.length <= 1
      ? optCols[0]?.key || ""
      : effectiveSortBy === "composite"
        ? "composite"
        : activeCol?.key || "";
  const top3 = optResult ? optResult.rows.filter((r) => r.rank !== null).slice(0, 3) : [];
  const bestRow = top3[0] || null;
  const seedRow = optResult?.seed_row || null;

  const colTitle = (c: EndpointColumn) => {
    const mod = lang === "en" ? c.module_title_en || c.module_title : c.module_title;
    const ep = lang === "en" ? c.label_en || c.label : c.label;
    return c.module_id === "F19" ? ep : mod;
  };

  const modeCards: Array<{
    id: OptimizeMode;
    title: string;
    desc: string;
  }> = [
    { id: "sub1", title: t.optModeSubTitle, desc: t.optModeSubDesc },
    { id: "indel1", title: t.optModeIndelTitle, desc: t.optModeIndelDesc },
    { id: "indel1_sub1", title: t.optModeBothTitle, desc: t.optModeBothDesc },
  ];

  const availableTargetIds = directions
    .filter((d) => !preview || (preview.module_compatibility[d.id]?.runnable ?? true))
    .map((d) => d.id);

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 18 }}>
      {/* Card 1: Seed Sequence Input & Single Check */}
      <section ref={seedInputRef} className="card">
        <div className="card-head">
          <div className="toolbar-group">
            <h2 className="card-title">{t.singleTitle}</h2>
            {seedMetrics && (
              <div className="inline-props-strip num">
                <span>{seedMetrics.len} aa</span>
                <span className="sep">·</span>
                <span>{t.propHydro} {seedMetrics.hydroPct}%</span>
                <span className="sep">·</span>
                <span>{t.propCharge} {seedMetrics.charge > 0 ? `+${seedMetrics.charge}` : seedMetrics.charge}</span>
              </div>
            )}
          </div>
          {isSeqValid && (
            <button type="button" className="btn-ghost" onClick={() => handleCopy(cleaned)}>
              {copiedSeq === cleaned ? <Check size={12} color="var(--green)" /> : <Copy size={12} />}
              {copiedSeq === cleaned ? t.copiedSeq : t.copySeq}
            </button>
          )}
        </div>

        <form onSubmit={handleAnalyze} style={{ display: "flex", flexDirection: "column", gap: 12 }}>
          <textarea
            className="textarea mono"
            style={{ minHeight: 82 }}
            value={sequence}
            onChange={(e) => setSequence(e.target.value)}
            placeholder={t.singlePlaceholder}
            spellCheck={false}
          />
          {seedHistory.length > 1 && (
            <div className="seed-trail" aria-label={t.optHistoryLabel}>
              <span className="field-label">{t.optHistoryLabel}</span>
              {seedHistory.map((item, idx) => (
                <span key={`${item}-${idx}`} className="inline-nowrap">
                  {idx > 0 && <ArrowRight size={11} color="var(--ink-tertiary)" />}
                  <button
                    type="button"
                    className={`trail-chip mono${item === cleaned ? " active" : ""}`}
                    onClick={() => handleAdoptSeed(item)}
                  >
                    {item.length <= 12 ? item : `${item.slice(0, 10)}…`}
                  </button>
                </span>
              ))}
            </div>
          )}
          <div className="toolbar" style={{ marginBottom: 0 }}>
            <div className="quick-row" style={{ marginTop: 0 }}>
              <span className="quick-label">{t.quickFill}</span>
              {["AEKLLYYKAWKL", "MTWNVWPR", "FRMLWKVLKPFL"].map((preset) => (
                <button
                  key={preset}
                  type="button"
                  className="btn-secondary"
                  onClick={() => {
                    setSequence(preset);
                    setSeedHistory([preset]);
                    if (encoderConfigured) void runBaselineEvaluation(preset);
                  }}
                >
                  {preset}
                </button>
              ))}
            </div>
            <Tooltip content={disabledReason}>
              <button
                type="submit"
                className="btn-primary"
                disabled={loading || Boolean(disabledReason)}
              >
                {loading ? t.runningBtn : t.runAll13}
              </button>
            </Tooltip>
          </div>
          {error && <div className="alert-error">{error}</div>}
        </form>
      </section>

      {/* Baseline 13-direction profile (unified panel with hairline grid) */}
      {row && (
        <section className="card">
          <div className="card-head">
            <h3 className="card-title">{t.profileTitle}</h3>
            <span className="card-sub mono">
              {row.sequence} · {row.length} aa
            </span>
          </div>

          <div className="profile-unified-grid">
            {columns.map((col) => {
              const cell = row.scores[col.key];
              const val = cell?.value;
              const isReady = val !== null && val !== undefined;
              const modTitle = lang === "en" ? col.module_title_en || col.module_title : col.module_title;
              const epLabel = lang === "en" ? col.label_en || col.label : col.label;
              const dirLabel =
                lang === "en" ? col.direction_label_en || col.direction_label : col.direction_label;
              const statusTxt = lang === "en" ? cell?.status_label_en || cell?.status_label : cell?.status_label;
              const barWidth = isReady
                ? col.key.startsWith("F24:")
                  ? 55
                  : Math.max(4, Math.min(100, (col.direction === "asc" ? 1 - val : val) * 100))
                : 0;
              const isTarget = optTargets.includes(col.module_id);

              return (
                <div key={col.key} className={`profile-row${isTarget ? " target-linked" : ""}`}>
                  <div className="profile-row-main">
                    <div className="profile-row-title">
                      <span className="dir-title-text">
                        {modTitle}
                        {col.module_id === "F19" ? ` · ${epLabel}` : ""}
                      </span>
                      <span className="card-sub">{dirLabel}</span>
                    </div>
                    {isReady ? (
                      <div className="profile-row-bar">
                        <div className="mini-bar-track" style={{ maxWidth: "100%", flex: 1 }}>
                          <div className="mini-bar-fill" style={{ width: `${barWidth}%` }} />
                        </div>
                      </div>
                    ) : (
                      <div style={{ marginTop: 2 }}>
                        <span className="pill warn">{statusTxt || "—"}</span>
                      </div>
                    )}
                  </div>
                  {isReady && (
                    <div className="profile-row-right">
                      <span className="mono" style={{ fontSize: 16, fontWeight: 650 }}>
                        {val.toFixed(4)}
                      </span>
                      <button
                        type="button"
                        className={`profile-opt-link${isTarget ? " active" : ""}`}
                        onClick={() => {
                          setOptTargets((prev) =>
                            prev.includes(col.module_id) ? prev : [...prev, col.module_id]
                          );
                          optStudioRef.current?.scrollIntoView({ behavior: "smooth", block: "start" });
                        }}
                      >
                        {isTarget ? (
                          <>
                            <Check size={11} /> {t.optTargetAddedBadge}
                          </>
                        ) : (
                          <>
                            {t.optTargetCardBtn} <ArrowRight size={11} />
                          </>
                        )}
                      </button>
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </section>
      )}

      {/* Card 2: Local Exhaustive Optimization Studio (connected directly to seed sequence above) */}
      <section ref={optStudioRef} className="card results-anchor">
        <div className="card-head">
          <div className="toolbar-group">
            <Sparkles size={16} color="var(--blue)" />
            <h2 className="card-title">{t.optTitle}</h2>
            {isSeqValid && (
              <span className="pill muted mono">
                {cleaned.length <= 18 ? cleaned : `${cleaned.slice(0, 14)}…`} · {cleaned.length} aa
              </span>
            )}
          </div>
          <div className="toolbar-group">
            <button
              type="button"
              className="btn-ghost"
              onClick={() => setOptTargets(availableTargetIds)}
            >
              {t.selectAll}
            </button>
            <button type="button" className="btn-ghost" onClick={() => setOptTargets([])}>
              {t.clearAll}
            </button>
          </div>
        </div>

        {/* Target directions */}
        <div className="opt-block">
          <div className="field-label" style={{ marginBottom: 8 }}>
            {t.optPickTargets}
          </div>
          <div className="opt-target-pills" role="group" aria-label={t.optPickTargets}>
            {directions.map((dir) => {
              const compat = preview?.module_compatibility[dir.id];
              const unavailable = Boolean(
                !encoderConfigured || (isSeqValid && compat && !compat.runnable)
              );
              const reason = !encoderConfigured
                ? t.reasonNoEncoder
                : compat && !compat.runnable
                  ? lang === "en"
                    ? compat.reason_en
                    : compat.reason_zh
                  : "";
              const selected = !unavailable && optTargets.includes(dir.id);
              const title = lang === "en" ? dir.title_en || dir.name_en : dir.title;
              const [low, high] = dir.training_length;
              const scope = low === high ? `${low} aa` : `${low}–${high} aa`;
              const baseCell =
                row && row.sequence === cleaned
                  ? Object.entries(row.scores).find(([k]) => k.startsWith(`${dir.id}:`))?.[1]
                  : undefined;
              const baseVal = baseCell?.value;

              const chip = (
                <button
                  type="button"
                  className={`opt-target-chip${selected ? " selected" : ""}${unavailable ? " unavailable" : ""}`}
                  aria-pressed={selected}
                  aria-disabled={unavailable}
                  onClick={() => {
                    if (unavailable) return;
                    setOptTargets((prev) =>
                      prev.includes(dir.id) ? prev.filter((id) => id !== dir.id) : [...prev, dir.id]
                    );
                  }}
                >
                  <span className="accent-dot" />
                  <span>{title}</span>
                  <span className="opt-chip-scope">{scope}</span>
                  {baseVal !== null && baseVal !== undefined && (
                    <span className="opt-chip-score mono">{baseVal.toFixed(2)}</span>
                  )}
                </button>
              );

              return unavailable ? (
                <Tooltip key={dir.id} content={reason}>
                  {chip}
                </Tooltip>
              ) : (
                <span key={dir.id}>{chip}</span>
              );
            })}
          </div>
        </div>

        {/* 3 Exhaustive Edit Scope Cards (Multi-select) */}
        <div className="opt-block" style={{ marginTop: 16 }}>
          <div className="dir-top" style={{ marginBottom: 8 }}>
            <span className="field-label">{t.optPickMode}</span>
            <div className="toolbar-group" style={{ gap: 2 }}>
              <button
                type="button"
                className="btn-ghost"
                onClick={() => setOptModes(availableModes)}
              >
                {t.selectAll}
              </button>
              <button type="button" className="btn-ghost" onClick={() => setOptModes([])}>
                {t.clearAll}
              </button>
            </div>
          </div>
          <div className="opt-modes-panel" role="group" aria-label={t.optPickMode}>
            {modeCards.map((mc) => {
              const info = preview?.modes[mc.id];
              const isEstimating = isSeqValid && (previewLoading || !info);
              const unavailable = Boolean(isSeqValid && !previewLoading && info && !info.runnable);
              const reason =
                !isEstimating && info && !info.runnable
                  ? lang === "en"
                    ? info.reason_en
                    : info.reason_zh
                  : "";
              const active = optModes.includes(mc.id) && !unavailable;

              const cardBtn = (
                <button
                  type="button"
                  role="checkbox"
                  aria-checked={active}
                  aria-disabled={unavailable}
                  className={`opt-mode-cell${active ? " selected" : ""}${unavailable ? " unavailable" : ""}`}
                  onClick={() => {
                    if (unavailable) return;
                    setOptModes((prev) =>
                      prev.includes(mc.id) ? prev.filter((m) => m !== mc.id) : [...prev, mc.id]
                    );
                  }}
                >
                  <div className="dir-top">
                    <strong style={{ fontSize: 14 }}>{mc.title}</strong>
                    {unavailable ? (
                      <span className="dir-ban" aria-hidden="true">
                        <Ban size={12} />
                      </span>
                    ) : (
                      <span className="dir-check square" aria-hidden="true">
                        <Check size={12} strokeWidth={2.5} />
                      </span>
                    )}
                  </div>
                  <div className="card-sub">{mc.desc}</div>
                  <div className="opt-mode-meta num">
                    {!isSeqValid
                      ? "—"
                      : isEstimating
                        ? t.optPreviewLoading
                        : info && info.runnable
                          ? t.optCountEst(info.variant_count, info.estimated_seconds)
                          : info && info.variant_count > 0
                            ? `${info.variant_count.toLocaleString()} · ${t.unavailableBadge}`
                            : t.unavailableBadge}
                  </div>
                </button>
              );

              return unavailable ? (
                <Tooltip key={mc.id} content={reason} className="tooltip-block">
                  {cardBtn}
                </Tooltip>
              ) : (
                <div key={mc.id} className="tile-slot">
                  {cardBtn}
                </div>
              );
            })}
          </div>
        </div>

        {/* Run Bar */}
        <div className="run-bar">
          {optRunning && optJob ? (
            <div className="progress-wrap">
              <div style={{ display: "flex", justifyContent: "space-between", fontSize: 12 }}>
                <span>
                  {optJob.status === "queued"
                    ? t.queuedProgress(optJob.queue_position)
                    : optJob.stage === "encoding" || optJob.stage === "scoring"
                      ? t.encodingProgress(optJob.completed, optJob.total)
                      : t.preparingProgress}
                </span>
                <span className="mono">{optJob.percent}%</span>
              </div>
              <div className="progress-track">
                <div className="progress-fill" style={{ width: `${optJob.percent}%` }} />
              </div>
            </div>
          ) : (
            <div className="card-sub num">
              {isSeqValid && combinedStats.count > 0
                ? runnableModes.length > 1
                  ? t.optModesSummary(runnableModes.length, combinedStats.count, combinedStats.seconds)
                  : t.optCountEst(combinedStats.count, combinedStats.seconds)
                : ""}
            </div>
          )}

          <div className="toolbar-group">
            {optRunning && (
              <button type="button" className="btn-secondary" onClick={handleCancelOptimize}>
                <X size={13} /> {t.optCancelBtn}
              </button>
            )}
            <Tooltip content={optDisabledReason}>
              <button
                type="button"
                className="btn-primary"
                disabled={optRunning || Boolean(optDisabledReason)}
                onClick={handleStartOptimize}
              >
                {optRunning ? t.runningBtn : t.optStartBtn}
              </button>
            </Tooltip>
          </div>
        </div>

        {optNotice && (
          <div className="card-sub" style={{ marginTop: 10 }}>
            {optNotice}
          </div>
        )}
        {optError && (
          <div className="alert-error" style={{ marginTop: 12 }}>
            {optError}
          </div>
        )}
      </section>

      {/* Card 3: Optimization Results (continuous below, never hides seed/settings above) */}
      {optResult && optJobId && (
        <section ref={optResultsRef} className="card results-anchor">
          <div className="card-head">
            <div>
              <h2 className="card-title">{t.optResultsTitle}</h2>
              <span className="card-sub num">
                {t.optResultsMeta(
                  optResult.total_count,
                  optResult.improved_count || 0,
                  optResult.filtered_count
                )}
              </span>
            </div>
            <div className="toolbar-group">
              <a
                className="btn-primary"
                href={exportUrl(optJobId, "xlsx", {
                  sort_by: sortBy || optResult.sort_by,
                  sort_order: sortOrder,
                  improved_only: improvedOnly,
                  edit_kind: editKind || undefined,
                  search,
                  lang,
                })}
              >
                <Download size={14} /> {t.exportExcel}
              </a>
              <a
                className="btn-secondary"
                href={exportUrl(optJobId, "csv", {
                  sort_by: sortBy || optResult.sort_by,
                  sort_order: sortOrder,
                  improved_only: improvedOnly,
                  edit_kind: editKind || undefined,
                  search,
                  lang,
                })}
              >
                CSV
              </a>
            </div>
          </div>

          {/* Seed Baseline vs Best Hit Strip */}
          {seedRow && bestRow && (
            <div className="opt-compare-banner">
              {primaryKey !== "composite" && activeCol ? (
                <>
                  <div className="opt-compare-item">
                    <span className="field-label">
                      {t.optBaselineLabel} · {colTitle(activeCol)}
                    </span>
                    <span className="mono" style={{ fontSize: 15, fontWeight: 600 }}>
                      {seedRow.scores[activeCol.key]?.value !== null &&
                      seedRow.scores[activeCol.key]?.value !== undefined
                        ? seedRow.scores[activeCol.key].value!.toFixed(4)
                        : "—"}
                    </span>
                  </div>
                  <ArrowRight size={16} color="var(--ink-tertiary)" />
                  <div className="opt-compare-item">
                    <span className="field-label">
                      {t.optBestLabel} · {formatEditLabel(bestRow, lang)}
                    </span>
                    <div className="inline-nowrap">
                      <span className="mono" style={{ fontSize: 16, fontWeight: 700, color: "var(--blue)" }}>
                        {bestRow.scores[activeCol.key]?.value?.toFixed(4) ?? "—"}
                      </span>
                      {bestRow.deltas?.[activeCol.key] && (
                        <span
                          className={`delta-pill mono ${
                            formatDelta(
                              bestRow.deltas[activeCol.key].delta,
                              bestRow.deltas[activeCol.key].favorable_delta
                            ).cls
                          }`}
                        >
                          {
                            formatDelta(
                              bestRow.deltas[activeCol.key].delta,
                              bestRow.deltas[activeCol.key].favorable_delta
                            ).text
                          }
                        </span>
                      )}
                    </div>
                  </div>
                </>
              ) : (
                <div className="opt-compare-metrics">
                  <div className="opt-compare-item">
                    <span className="field-label">{t.optBaselineLabel}</span>
                    <span className="mono" style={{ fontSize: 13.5, fontWeight: 600 }}>
                      {seedRow.sequence}
                    </span>
                  </div>
                  <ArrowRight size={15} color="var(--ink-tertiary)" />
                  {optCols.map((c) => {
                    const sVal = seedRow.scores[c.key]?.value;
                    const bVal = bestRow.scores[c.key]?.value;
                    const dInfo = bestRow.deltas?.[c.key];
                    const dFmt = dInfo ? formatDelta(dInfo.delta, dInfo.favorable_delta) : null;
                    return (
                      <div key={c.key} className="opt-compare-item">
                        <span className="field-label">{colTitle(c)}</span>
                        <div className="inline-nowrap">
                          <span className="mono" style={{ fontSize: 13, color: "var(--ink-secondary)" }}>
                            {sVal !== null && sVal !== undefined ? sVal.toFixed(4) : "—"}
                          </span>
                          <span style={{ color: "var(--ink-tertiary)", fontSize: 12 }}>→</span>
                          <span className="mono" style={{ fontSize: 13.5, fontWeight: 700, color: "var(--blue)" }}>
                            {bVal !== null && bVal !== undefined ? bVal.toFixed(4) : "—"}
                          </span>
                          {dFmt && <span className={`delta-pill mono ${dFmt.cls}`}>{dFmt.text}</span>}
                        </div>
                      </div>
                    );
                  })}
                </div>
              )}
            </div>
          )}

          {/* Top 3 Candidates */}
          {optResult.page === 1 && top3.length >= 1 && (
            <div className="podium-grid" style={{ marginTop: 12 }}>
              {top3.map((cand, idx) => {
                const pVal =
                  primaryKey === "composite"
                    ? cand.composite_score
                    : cand.scores[primaryKey]?.value ?? null;
                const compDelta =
                  primaryKey === "composite" &&
                  cand.composite_score !== null &&
                  optResult.seed_composite_score !== null &&
                  optResult.seed_composite_score !== undefined
                    ? cand.composite_score - optResult.seed_composite_score
                    : null;
                const dInfo = primaryKey !== "composite" ? cand.deltas?.[primaryKey] : undefined;
                const dFmt = dInfo
                  ? formatDelta(dInfo.delta, dInfo.favorable_delta)
                  : compDelta !== null
                    ? {
                        text: `${compDelta >= 0 ? "+" : ""}${compDelta.toFixed(1)}`,
                        cls: compDelta > 1e-4 ? "delta-good" : compDelta < -1e-4 ? "delta-bad" : "delta-flat",
                      }
                    : null;

                return (
                  <div key={`${cand.sequence}-${idx}`} className="podium-card opt-podium">
                    <div className="dir-top" style={{ width: "100%" }}>
                      <span className={`podium-rank podium-${idx + 1} num`}>#{cand.rank}</span>
                      <span className={`edit-badge ${editBadgeClass(cand.edit_kind)} mono`}>
                        {formatEditLabel(cand, lang)}
                      </span>
                    </div>
                    <div
                      className="opt-podium-seq"
                      onClick={() => setDetailRow(cand)}
                      style={{ cursor: "pointer" }}
                    >
                      <SequenceDiff row={cand} />
                    </div>
                    <div className="dir-top" style={{ width: "100%" }}>
                      <div className="toolbar-group">
                        <span className="podium-score mono">
                          {pVal !== null
                            ? primaryKey === "composite"
                              ? pVal.toFixed(1)
                              : pVal.toFixed(4)
                            : "—"}
                        </span>
                        {dFmt && <span className={`delta-pill mono ${dFmt.cls}`}>{dFmt.text}</span>}
                      </div>
                      <button
                        type="button"
                        className="btn-ghost"
                        onClick={() => handleAdoptSeed(cand.sequence)}
                      >
                        <RotateCcw size={11} /> {t.optSetSeed}
                      </button>
                    </div>
                  </div>
                );
              })}
            </div>
          )}

          {/* Filter Toolbar */}
          <div className="toolbar" style={{ marginTop: 14 }}>
            <div className="toolbar-group">
              {optCols.length > 1 && (
                <select
                  className="select"
                  style={{ width: "auto", minWidth: 165 }}
                  value={sortBy || optResult.sort_by}
                  onChange={(e) => {
                    const key = e.target.value;
                    if (key === "composite") {
                      setSortBy("composite");
                      setSortOrder("desc");
                    } else {
                      const col = optCols.find((c) => c.key === key);
                      setSortBy(key);
                      setSortOrder(col?.direction || "desc");
                    }
                    setPage(1);
                  }}
                >
                  <option value="composite">{t.compositeOption}</option>
                  {optCols.map((c) => (
                    <option key={c.key} value={c.key}>
                      {colTitle(c)} ({lang === "en" ? c.direction_label_en || c.direction_label : c.direction_label})
                    </option>
                  ))}
                </select>
              )}

              <button
                type="button"
                className="btn-secondary"
                onClick={() => {
                  setSortOrder((o) => (o === "desc" ? "asc" : "desc"));
                  setPage(1);
                }}
              >
                {sortOrder === "desc" ? <ArrowDown size={13} /> : <ArrowUp size={13} />}
                {sortOrder === "desc" ? t.orderDesc : t.orderAsc}
              </button>

              <button
                type="button"
                className={`toggle-chip${improvedOnly ? " active" : ""}`}
                onClick={() => {
                  setImprovedOnly((v) => !v);
                  setPage(1);
                }}
              >
                {t.optImprovedOnly}
              </button>

              {(() => {
                const usedModes = new Set(
                  optResult.modes && optResult.modes.length > 0
                    ? optResult.modes
                    : optResult.mode && optResult.mode !== "multi"
                      ? [optResult.mode]
                      : ALL_MODES
                );
                if (usedModes.size === 1 && usedModes.has("sub1")) return null;
                return (
                  <select
                    className="select"
                    style={{ width: "auto", minWidth: 112 }}
                    value={editKind}
                    onChange={(e) => {
                      setEditKind(e.target.value);
                      setPage(1);
                    }}
                  >
                    <option value="">{t.optAllEdits}</option>
                    {usedModes.has("sub1") && (
                      <option value="sub">{lang === "en" ? "Substitution" : "替换 1 位"}</option>
                    )}
                    {usedModes.has("indel1") && (
                      <>
                        <option value="ins">{lang === "en" ? "Insertion (+1)" : "插入 (+1)"}</option>
                        <option value="del">{lang === "en" ? "Deletion (-1)" : "缺失 (-1)"}</option>
                      </>
                    )}
                    {usedModes.has("indel1_sub1") && (
                      <>
                        <option value="ins_sub">{lang === "en" ? "Ins + Sub" : "插入 + 替换"}</option>
                        <option value="del_sub">{lang === "en" ? "Del + Sub" : "缺失 + 替换"}</option>
                      </>
                    )}
                  </select>
                );
              })()}
            </div>

            <div style={{ position: "relative", minWidth: 155, flex: "1 1 170px", maxWidth: 215 }}>
              <Search
                size={14}
                style={{
                  position: "absolute",
                  left: 10,
                  top: "50%",
                  transform: "translateY(-50%)",
                  color: "var(--ink-tertiary)",
                }}
              />
              <input
                className="input"
                style={{ paddingLeft: 30 }}
                value={search}
                onChange={(e) => {
                  setSearch(e.target.value);
                  setPage(1);
                }}
                placeholder={t.optSearchPlaceholder}
              />
            </div>
          </div>

          {/* Results Table */}
          <div className="table-scroll" style={{ display: "block" }}>
            <table className="rank-table">
              <thead>
                <tr>
                  <th>{t.colRank}</th>
                  <th>{t.optColEdit}</th>
                  <th>{t.colSeq}</th>
                  {primaryKey === "composite" && <th>{t.colComposite}</th>}
                  {optCols.map((c) => (
                    <th key={c.key}>{colTitle(c)}</th>
                  ))}
                  <th>{t.optColAction}</th>
                </tr>
              </thead>
              <tbody>
                {optResult.rows.map((cand) => (
                  <tr key={`${cand.original_row}-${cand.sequence}`} onClick={() => setDetailRow(cand)}>
                    <td>
                      <span className={`rank-badge num${cand.rank && cand.rank <= 3 ? " top3" : ""}`}>
                        {cand.rank ?? "—"}
                      </span>
                    </td>
                    <td>
                      <span className={`edit-badge ${editBadgeClass(cand.edit_kind)} mono`}>
                        {formatEditLabel(cand, lang)}
                      </span>
                    </td>
                    <td>
                      <div className="seq-cell" style={{ maxWidth: 320 }}>
                        <SequenceDiff row={cand} />
                        <span className="len-tag num">{cand.length}aa</span>
                      </div>
                    </td>
                    {primaryKey === "composite" && (
                      <td className="mono" style={{ fontWeight: 600 }}>
                        {cand.composite_score !== null ? cand.composite_score.toFixed(1) : "—"}
                      </td>
                    )}
                    {optCols.map((c) => {
                      const cell = cand.scores[c.key];
                      const val = cell?.value;
                      const dInfo = cand.deltas?.[c.key];
                      const dFmt = dInfo ? formatDelta(dInfo.delta, dInfo.favorable_delta) : null;
                      return (
                        <td key={c.key}>
                          {val !== null && val !== undefined ? (
                            <div className="inline-nowrap">
                              <span className="mono" style={{ fontWeight: 600 }}>
                                {val.toFixed(4)}
                              </span>
                              {dFmt && <span className={`delta-pill mono ${dFmt.cls}`}>{dFmt.text}</span>}
                            </div>
                          ) : (
                            <span className="card-sub">
                              {(lang === "en" ? cell?.status_label_en : cell?.status_label) || "—"}
                            </span>
                          )}
                        </td>
                      );
                    })}
                    <td onClick={(e) => e.stopPropagation()}>
                      <div className="inline-nowrap" style={{ gap: 4 }}>
                        <button
                          type="button"
                          className="btn-ghost"
                          onClick={() => handleAdoptSeed(cand.sequence)}
                        >
                          <RotateCcw size={12} /> {t.optSetSeed}
                        </button>
                        <button
                          type="button"
                          className="btn-ghost"
                          onClick={() => handleCopy(cand.sequence)}
                          title={t.copySeq}
                        >
                          {copiedSeq === cand.sequence ? (
                            <Check size={12} color="var(--green)" />
                          ) : (
                            <Copy size={12} />
                          )}
                        </button>
                      </div>
                    </td>
                  </tr>
                ))}
                {optResult.rows.length === 0 && (
                  <tr>
                    <td
                      colSpan={optCols.length + 5}
                      style={{ textAlign: "center", padding: "26px 10px", color: "var(--ink-secondary)" }}
                    >
                      {t.emptyFilter}
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>

          {optResult.total_pages > 1 && (
            <div className="pager">
              <span className="card-sub num">
                {t.pageInfo(optResult.page, optResult.total_pages, optResult.rows.length, optResult.filtered_count)}
              </span>
              <div className="toolbar-group">
                <button
                  type="button"
                  className="btn-secondary"
                  disabled={optResult.page <= 1}
                  onClick={() => setPage((p) => p - 1)}
                >
                  <ChevronLeft size={14} /> {t.prevPage}
                </button>
                <button
                  type="button"
                  className="btn-secondary"
                  disabled={optResult.page >= optResult.total_pages}
                  onClick={() => setPage((p) => p + 1)}
                >
                  {t.nextPage} <ChevronRight size={14} />
                </button>
              </div>
            </div>
          )}
        </section>
      )}

      <DetailDrawer
        lang={lang}
        row={detailRow}
        columns={optCols.length ? optCols : columns}
        onClose={() => setDetailRow(null)}
        onOptimize={(seq) => {
          setDetailRow(null);
          handleAdoptSeed(seq);
        }}
      />
    </div>
  );
}
