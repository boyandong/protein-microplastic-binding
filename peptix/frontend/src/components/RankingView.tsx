import { ArrowDown, ArrowUp, ChevronLeft, ChevronRight, Download, Search, Sparkles } from "lucide-react";
import { UI_TEXT } from "../i18n";
import type { EndpointColumn, Lang, RankedResult, RankedRow } from "../types";

interface Props {
  lang: Lang;
  jobId: string;
  result: RankedResult;
  sortBy: string;
  sortOrder: "asc" | "desc";
  applicableOnly: boolean;
  search: string;
  onSortChange: (sortBy: string, sortOrder: "asc" | "desc") => void;
  onToggleApplicable: () => void;
  onSearchChange: (val: string) => void;
  onPageChange: (page: number) => void;
  onSelectRow: (row: RankedRow) => void;
  onOptimizeRow?: (row: RankedRow) => void;
  exportHrefXlsx: string;
  exportHrefCsv: string;
}

function barPercent(
  value: number | null,
  colKey: string,
  allRows: RankedRow[],
  direction: "asc" | "desc"
): number {
  if (value === null) return 0;
  if (colKey === "composite") {
    return Math.max(4, Math.min(100, value));
  }
  if (!colKey.startsWith("F24:")) {
    const raw = direction === "asc" ? 1 - value : value;
    return Math.max(4, Math.min(100, raw * 100));
  }
  const vals = allRows
    .map((r) => r.scores[colKey]?.value)
    .filter((v): v is number => typeof v === "number");
  if (vals.length <= 1) return 60;
  const min = Math.min(...vals);
  const max = Math.max(...vals);
  if (max === min) return 60;
  const normalized = (max - value) / (max - min);
  return Math.max(6, Math.min(100, normalized * 100));
}

export function RankingView({
  lang,
  result,
  sortBy,
  sortOrder,
  applicableOnly,
  search,
  onSortChange,
  onToggleApplicable,
  onSearchChange,
  onPageChange,
  onSelectRow,
  onOptimizeRow,
  exportHrefXlsx,
  exportHrefCsv,
}: Props) {
  const t = UI_TEXT[lang];
  const columns: EndpointColumn[] = result.endpoint_columns;
  const activeCol = columns.find((c) => c.key === sortBy);
  const showComposite = columns.length > 1;

  const colTitle = (c: EndpointColumn) => {
    const mod = lang === "en" ? c.module_title_en || c.module_title : c.module_title;
    const ep = lang === "en" ? c.label_en || c.label : c.label;
    return c.module_id === "F19" ? ep : mod;
  };

  const handleHeaderSort = (key: string, defaultDir: "asc" | "desc") => {
    if (sortBy === key) {
      onSortChange(key, sortOrder === "desc" ? "asc" : "desc");
    } else {
      onSortChange(key, defaultDir);
    }
  };

  const top3 = result.rows.filter((r) => r.rank !== null).slice(0, 3);
  const primaryKey = sortBy === "composite" ? "composite" : (activeCol?.key || columns[0]?.key);
  const primaryDir = sortBy === "composite" ? "desc" : (activeCol?.direction || "desc");

  return (
    <section className="card">
      <div className="card-head">
        <div>
          <h2 className="card-title">{t.leaderboardTitle}</h2>
          <span className="card-sub num">
            {t.leaderboardMeta(
              result.total_count,
              result.unique_valid_count,
              result.applicable_count,
              result.filtered_count
            )}
          </span>
        </div>
        <div className="toolbar-group">
          <a className="btn-primary" href={exportHrefXlsx}>
            <Download size={14} /> {t.exportExcel}
          </a>
          <a className="btn-secondary" href={exportHrefCsv}>
            CSV
          </a>
        </div>
      </div>

      {/* Top 3 Podium Spotlight (shown on page 1) */}
      {result.page === 1 && top3.length >= 2 && (
        <div>
          <div className="field-label" style={{ marginBottom: 8 }}>{t.podiumTitle}</div>
          <div className="podium-grid">
            {top3.map((row, idx) => {
              const pVal =
                primaryKey === "composite"
                  ? row.composite_score
                  : row.scores[primaryKey]?.value ?? null;
              const pct = barPercent(pVal, primaryKey, result.rows, primaryDir);
              return (
                <button
                  key={`${row.original_row}-${row.sequence}`}
                  type="button"
                  className="podium-card"
                  onClick={() => onSelectRow(row)}
                >
                  <div className="dir-top" style={{ width: "100%" }}>
                    <span className={`podium-rank podium-${idx + 1} num`}>#{row.rank}</span>
                    <span className="len-tag num">{row.length} aa</span>
                  </div>
                  <div
                    style={{
                      fontSize: 13,
                      fontWeight: 600,
                      overflow: "hidden",
                      textOverflow: "ellipsis",
                      whiteSpace: "nowrap",
                      width: "100%",
                    }}
                  >
                    {row.display_id}
                  </div>
                  <div
                    className="mono"
                    style={{
                      fontSize: 12,
                      color: "var(--ink-secondary)",
                      overflow: "hidden",
                      textOverflow: "ellipsis",
                      whiteSpace: "nowrap",
                      width: "100%",
                    }}
                  >
                    {row.sequence}
                  </div>
                  <div style={{ display: "flex", alignItems: "baseline", justifyContent: "space-between", width: "100%" }}>
                    <span className="podium-score mono">
                      {pVal !== null
                        ? primaryKey === "composite"
                          ? pVal.toFixed(1)
                          : pVal.toFixed(4)
                        : "—"}
                    </span>
                    <span className="card-sub">
                      {primaryKey === "composite" ? t.colComposite : activeCol ? colTitle(activeCol) : ""}
                    </span>
                  </div>
                  <div className="mini-bar-track" style={{ maxWidth: "100%", marginTop: 0 }}>
                    <div className="mini-bar-fill" style={{ width: `${pct}%` }} />
                  </div>
                </button>
              );
            })}
          </div>
        </div>
      )}

      <div className="toolbar">
        <div className="toolbar-group">
          <select
            className="select"
            style={{ width: "auto", minWidth: 220 }}
            aria-label={t.leaderboardTitle}
            value={sortBy}
            onChange={(e) => {
              const key = e.target.value;
              if (key === "composite") {
                onSortChange("composite", "desc");
              } else {
                const col = columns.find((c) => c.key === key);
                onSortChange(key, col?.direction || "desc");
              }
            }}
          >
            {showComposite && <option value="composite">{t.compositeOption}</option>}
            {columns.map((c) => {
              const mod = lang === "en" ? c.module_title_en || c.module_title : c.module_title;
              const ep = lang === "en" ? c.label_en || c.label : c.label;
              const dir = lang === "en" ? c.direction_label_en || c.direction_label : c.direction_label;
              return (
                <option key={c.key} value={c.key}>
                  {mod}
                  {c.module_id === "F19" ? ` · ${ep}` : ""} ({dir})
                </option>
              );
            })}
          </select>

          <button
            type="button"
            className="btn-secondary"
            onClick={() => onSortChange(sortBy, sortOrder === "desc" ? "asc" : "desc")}
          >
            {sortOrder === "desc" ? <ArrowDown size={13} /> : <ArrowUp size={13} />}
            {sortOrder === "desc" ? t.orderDesc : t.orderAsc}
          </button>

          <button
            type="button"
            className={`toggle-chip${applicableOnly ? " active" : ""}`}
            onClick={onToggleApplicable}
          >
            {t.applicableOnly}
          </button>
        </div>

        <div style={{ position: "relative", minWidth: 200, flex: "0 1 240px" }}>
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
            onChange={(e) => onSearchChange(e.target.value)}
            placeholder={t.searchPlaceholder}
            aria-label={t.searchPlaceholder}
          />
        </div>
      </div>

      {/* Desktop table */}
      <div className="table-scroll">
        <table className="rank-table">
          <thead>
            <tr>
              <th>{t.colRank}</th>
              <th>{t.colId}</th>
              <th>{t.colSeq}</th>
              {sortBy === "composite" && (
                <th>
                  <button
                    type="button"
                    className="active-col"
                    onClick={() => handleHeaderSort("composite", "desc")}
                  >
                    {t.colComposite} {sortOrder === "desc" ? "↓" : "↑"}
                  </button>
                </th>
              )}
              {columns.map((c) => {
                const isMain = sortBy === c.key;
                return (
                  <th key={c.key}>
                    <button
                      type="button"
                      className={isMain ? "active-col" : ""}
                      onClick={() => handleHeaderSort(c.key, c.direction)}
                    >
                      {colTitle(c)}
                      {isMain ? (sortOrder === "desc" ? " ↓" : " ↑") : ""}
                    </button>
                  </th>
                );
              })}
              <th>{t.colStatus}</th>
              {onOptimizeRow && <th>{t.optColAction}</th>}
            </tr>
          </thead>
          <tbody>
            {result.rows.map((row) => {
              const overallTxt =
                lang === "en"
                  ? row.overall_status_label_en || row.overall_status_label
                  : row.overall_status_label;
              return (
                <tr key={`${row.original_row}-${row.sequence}`} onClick={() => onSelectRow(row)}>
                  <td>
                    <span className={`rank-badge num${row.rank && row.rank <= 3 ? " top3" : ""}`}>
                      {row.rank ?? "—"}
                    </span>
                  </td>
                  <td style={{ maxWidth: 140, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                    {row.display_id}
                  </td>
                  <td>
                    <div className="seq-cell">
                      <span className="seq-text mono">{row.sequence || "—"}</span>
                      <span className="len-tag num">{row.length}aa</span>
                    </div>
                  </td>
                  {sortBy === "composite" && (
                    <td className="score-bar-cell">
                      {row.composite_score !== null ? (
                        <>
                          <span className="mono" style={{ fontWeight: 600 }}>
                            {row.composite_score.toFixed(1)}
                          </span>
                          <div className="mini-bar-track">
                            <div
                              className="mini-bar-fill"
                              style={{ width: `${barPercent(row.composite_score, "composite", result.rows, "desc")}%` }}
                            />
                          </div>
                        </>
                      ) : (
                        <span className="card-sub">—</span>
                      )}
                    </td>
                  )}
                  {columns.map((c) => {
                    const cell = row.scores[c.key];
                    const val = cell?.value;
                    const isMain = sortBy === c.key;
                    const cellLabel = lang === "en" ? cell?.status_label_en || cell?.status_label : cell?.status_label;
                    return (
                      <td key={c.key} className={isMain ? "score-bar-cell" : ""}>
                        {val !== null && val !== undefined ? (
                          <>
                            <span className="mono" style={{ fontWeight: isMain ? 600 : 400 }}>
                              {val.toFixed(4)}
                            </span>
                            {isMain && (
                              <div className="mini-bar-track">
                                <div
                                  className="mini-bar-fill"
                                  style={{ width: `${barPercent(val, c.key, result.rows, c.direction)}%` }}
                                />
                              </div>
                            )}
                          </>
                        ) : (
                          <span className="card-sub">{cellLabel || "—"}</span>
                        )}
                      </td>
                    );
                  })}
                  <td>
                    {row.benchmark_matches.length > 0 ? (
                      <span className="pill ok">{t.statusHit}</span>
                    ) : row.sort_applicable ? (
                      <span className="pill muted">{t.statusReady}</span>
                    ) : (
                      <span className="pill warn">{overallTxt}</span>
                    )}
                  </td>
                  {onOptimizeRow && (
                    <td onClick={(e) => e.stopPropagation()}>
                      {row.valid_sequence && (
                        <button
                          type="button"
                          className="btn-ghost"
                          onClick={() => onOptimizeRow(row)}
                        >
                          <Sparkles size={12} /> {t.optimizeSeqAction}
                        </button>
                      )}
                    </td>
                  )}
                </tr>
              );
            })}
            {result.rows.length === 0 && (
              <tr>
                <td colSpan={columns.length + (onOptimizeRow ? 6 : 5)} style={{ textAlign: "center", padding: "28px 10px", color: "var(--ink-secondary)" }}>
                  {t.emptyFilter}
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>

      {/* Mobile card stack */}
      <div className="mobile-list">
        {result.rows.map((row) => {
          const primaryValue =
            primaryKey === "composite"
              ? row.composite_score
              : row.scores[primaryKey]?.value ?? null;
          const overallTxt =
            lang === "en"
              ? row.overall_status_label_en || row.overall_status_label
              : row.overall_status_label;
          return (
            <button
              key={`${row.original_row}-${row.sequence}`}
              type="button"
              className="mobile-item"
              onClick={() => onSelectRow(row)}
            >
              <div className="dir-top" style={{ width: "100%" }}>
                <div className="toolbar-group">
                  <span className={`rank-badge num${row.rank && row.rank <= 3 ? " top3" : ""}`}>
                    #{row.rank ?? "—"}
                  </span>
                  <strong style={{ fontSize: 13 }}>{row.display_id}</strong>
                  <span className="len-tag num">{row.length}aa</span>
                </div>
                <span className={`pill ${row.sort_applicable ? "muted" : "warn"}`}>
                  {row.sort_applicable ? t.statusReady : overallTxt}
                </span>
              </div>
              <div className="mono" style={{ fontSize: 13, wordBreak: "break-all" }}>
                {row.sequence}
              </div>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", width: "100%" }}>
                <span className="card-sub">
                  {primaryKey === "composite" ? t.colComposite : activeCol ? colTitle(activeCol) : ""}
                </span>
                <span className="mono" style={{ fontWeight: 600 }}>
                  {primaryValue !== null
                    ? primaryKey === "composite"
                      ? primaryValue.toFixed(1)
                      : primaryValue.toFixed(4)
                    : overallTxt}
                </span>
              </div>
            </button>
          );
        })}
      </div>

      {result.total_pages > 1 && (
        <div className="pager">
          <span className="card-sub num">
            {t.pageInfo(result.page, result.total_pages, result.rows.length, result.filtered_count)}
          </span>
          <div className="toolbar-group">
            <button
              type="button"
              className="btn-secondary"
              disabled={result.page <= 1}
              onClick={() => onPageChange(result.page - 1)}
            >
              <ChevronLeft size={14} /> {t.prevPage}
            </button>
            <button
              type="button"
              className="btn-secondary"
              disabled={result.page >= result.total_pages}
              onClick={() => onPageChange(result.page + 1)}
            >
              {t.nextPage} <ChevronRight size={14} />
            </button>
          </div>
        </div>
      )}
    </section>
  );
}
