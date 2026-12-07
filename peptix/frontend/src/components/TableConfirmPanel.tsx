import { useEffect, useRef, useState } from "react";
import { Check, CheckCircle2, ChevronDown, ChevronUp, FileSpreadsheet, Upload } from "lucide-react";
import { UI_TEXT } from "../i18n";
import type { Lang, ParsedTable } from "../types";

interface Props {
  lang: Lang;
  parsed: ParsedTable;
  confirmed: boolean;
  onConfirmToggle: () => void;
  onInspect: (opts: {
    sheet_name?: string;
    header_row?: number;
    sequence_col?: string;
    id_col?: string;
  }) => void;
  onReplaceFile: () => void;
  onShowPaste: () => void;
}

export function TableConfirmPanel({
  lang,
  parsed,
  confirmed,
  onConfirmToggle,
  onInspect,
  onReplaceFile,
  onShowPaste,
}: Props) {
  const t = UI_TEXT[lang];
  const gridScrollRef = useRef<HTMLDivElement>(null);
  const [previewOpen, setPreviewOpen] = useState(true);

  useEffect(() => {
    setPreviewOpen(!confirmed);
  }, [confirmed, parsed.table_id, parsed.selected_sheet]);

  useEffect(() => {
    const box = gridScrollRef.current;
    if (!box) return;
    const seqHeader = box.querySelector<HTMLElement>("[data-seq-col='1']");
    if (seqHeader) {
      const targetLeft = Math.max(0, seqHeader.offsetLeft - box.clientWidth / 2 + seqHeader.offsetWidth / 2);
      box.scrollTo({ left: targetLeft, behavior: "smooth" });
    }
  }, [parsed.table_id, parsed.selected_sheet, parsed.sequence_col_idx]);

  const rawGrid = parsed.raw_preview;
  const extracted = parsed.extracted_preview || [];

  return (
    <div className="confirm-shell">
      {/* Top file + actions bar */}
      <div className="file-meta-bar">
        <div className="toolbar-group">
          <span className="file-badge">
            <FileSpreadsheet size={15} color="var(--blue)" />
            <strong>{parsed.filename}</strong>
          </span>
          <span className="card-sub num">
            {t.statsText(parsed.valid_rows, parsed.total_rows, parsed.unique_valid_sequences)}
          </span>
        </div>

        <div className="toolbar-group">
          {confirmed && (
            <button
              type="button"
              className="btn-ghost"
              onClick={() => setPreviewOpen((v) => !v)}
            >
              {previewOpen ? <ChevronUp size={13} /> : <ChevronDown size={13} />}
              {previewOpen ? t.collapsePreview : t.expandPreview}
            </button>
          )}
          <button type="button" className="btn-secondary" onClick={onReplaceFile}>
            <Upload size={12} /> {t.replaceFile}
          </button>
          <button type="button" className="btn-ghost" onClick={onShowPaste}>
            {t.pasteAction}
          </button>
        </div>
      </div>

      {confirmed && !previewOpen && (
        <div className="confirmed-summary-bar">
          <div className="toolbar-group">
            <span className="detect-pill">
              <CheckCircle2 size={13} /> {t.confirmedBtn}
            </span>
            <span className="card-sub num">
              {t.seqColLabel}「<strong style={{ color: "var(--ink)" }}>{parsed.sequence_col}</strong>」· {parsed.unique_valid_sequences}{" "}
              {lang === "en" ? "unique" : "条唯一序列"}
            </span>
          </div>
          <button type="button" className="btn-ghost" onClick={() => setPreviewOpen(true)}>
            {t.expandPreview}
          </button>
        </div>
      )}

      {(!confirmed || previewOpen) && (
        <>
          {/* Sheet selector tabs (if multi-sheet Excel) */}
      {parsed.sheets.length > 1 && (
        <div className="sheet-tabs" role="tablist" aria-label={t.sheetLabel}>
          <span className="sheet-tabs-label">{t.sheetLabel}</span>
          {parsed.sheets.map((s) => (
            <button
              key={s}
              type="button"
              role="tab"
              aria-selected={s === parsed.selected_sheet}
              className={`sheet-tab${s === parsed.selected_sheet ? " active" : ""}`}
              onClick={() => onInspect({ sheet_name: s })}
            >
              {s}
            </button>
          ))}
        </div>
      )}

      {/* Compact column mapping bar */}
      <div className="mapping-strip">
        <div className="mapping-fields">
          <div className="field-inline">
            <span className="field-label">{t.seqColLabel}</span>
            <select
              className="select seq-select"
              value={parsed.sequence_col}
              onChange={(e) =>
                onInspect({ sequence_col: e.target.value, id_col: parsed.id_col })
              }
            >
              {parsed.headers.map((h) => (
                <option key={h} value={h}>{h}</option>
              ))}
            </select>
          </div>
          <div className="field-inline">
            <span className="field-label">{t.idColLabel}</span>
            <select
              className="select"
              value={parsed.id_col}
              onChange={(e) =>
                onInspect({ sequence_col: parsed.sequence_col, id_col: e.target.value })
              }
            >
              <option value="">{t.autoRowId}</option>
              {parsed.headers.map((h) => (
                <option key={h} value={h}>{h}</option>
              ))}
            </select>
          </div>
        </div>
      </div>

      {/* Side-by-side comparison: Original File Preview (light green highlight) vs Extracted Peptide List */}
      <div className="compare-split">
        {/* Left: Raw Excel Grid */}
        {rawGrid && rawGrid.rows.length > 0 && (
          <div className="compare-pane">
            <div className="pane-head">
              <strong>{t.rawGridTitle}</strong>
              <span className="card-sub">{t.rawGridHint}</span>
            </div>
            <div className="raw-grid-scroll" ref={gridScrollRef}>
              <table className="raw-grid-table">
                <thead>
                  <tr>
                    <th className="row-num-col">#</th>
                    {rawGrid.col_letters.map((letter, cIdx) => {
                      const isSeq = cIdx === parsed.sequence_col_idx;
                      const isId = parsed.id_col_idx !== null && cIdx === parsed.id_col_idx;
                      const targetHeader = parsed.headers[cIdx];
                      return (
                        <th
                          key={letter}
                          data-seq-col={isSeq ? "1" : undefined}
                          className={`${isSeq ? "is-seq-col" : ""}${isId ? " is-id-col" : ""}${targetHeader ? " clickable-col" : ""}`}
                          onClick={() => {
                            if (targetHeader) {
                              onInspect({ sequence_col: targetHeader, id_col: parsed.id_col });
                            }
                          }}
                          title={targetHeader ? `${targetHeader}` : undefined}
                        >
                          <div className="col-letter-row">
                            <span>{letter}</span>
                            {isSeq && <span className="col-badge seq">{t.colTagSeq}</span>}
                            {isId && !isSeq && <span className="col-badge id">{t.colTagId}</span>}
                          </div>
                        </th>
                      );
                    })}
                  </tr>
                </thead>
                <tbody>
                  {rawGrid.rows.map((r) => {
                    const isSkipped = r.row_index < rawGrid.header_row;
                    const isHeader = r.row_index === rawGrid.header_row;
                    const isSubHeader =
                      r.row_index > rawGrid.header_row && r.row_index < rawGrid.data_start_row;
                    return (
                      <tr
                        key={r.row_index}
                        className={
                          isSkipped
                            ? "row-skipped"
                            : isHeader
                              ? "row-header"
                              : isSubHeader
                                ? "row-subheader"
                                : ""
                        }
                      >
                        <td className="row-num-cell">
                          <button
                            type="button"
                            className="row-pick-btn"
                            title={t.setHeaderTip}
                            onClick={() => onInspect({ header_row: r.row_index })}
                          >
                            {r.excel_row}
                            {isHeader && <span className="row-tag head">{t.rowTagHeader}</span>}
                            {isSubHeader && <span className="row-tag sub">{t.rowTagSub}</span>}
                            {isSkipped && <span className="row-tag skip">{t.rowTagSkip}</span>}
                          </button>
                        </td>
                        {r.cells.map((cell, cIdx) => {
                          const isSeq = cIdx === parsed.sequence_col_idx && !isSkipped;
                          const isId = parsed.id_col_idx !== null && cIdx === parsed.id_col_idx && !isSkipped;
                          const targetHeader = parsed.headers[cIdx];
                          return (
                            <td
                              key={cIdx}
                              className={`${isSeq ? "is-seq-col" : ""}${isId ? " is-id-col" : ""}${targetHeader && isHeader ? " clickable-col" : ""}`}
                              onClick={() => {
                                if (targetHeader) {
                                  onInspect({ sequence_col: targetHeader, id_col: parsed.id_col });
                                }
                              }}
                              title={cell || undefined}
                            >
                              {cell}
                            </td>
                          );
                        })}
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        )}

        {/* Right: Extracted Peptides Comparison List */}
        <div className="compare-pane extracted-pane">
          <div className="pane-head">
            <strong>{t.extractedTitle}</strong>
            <span className="card-sub num">{t.extractedHint(extracted.length)}</span>
          </div>
          <div className="extracted-scroll">
            <table className="extracted-table">
              <thead>
                <tr>
                  <th>{t.colRawRow}</th>
                  <th>{t.colId}</th>
                  <th>{t.colCleanSeq}</th>
                  <th>{t.colValid}</th>
                </tr>
              </thead>
              <tbody>
                {extracted.map((item) => (
                  <tr key={item.excel_row} className={item.valid ? "ext-valid-row" : "ext-invalid-row"}>
                    <td className="num muted-cell">#{item.excel_row}</td>
                    <td className="ext-id-cell" title={item.id}>{item.id}</td>
                    <td className="ext-seq-cell">
                      {item.cleaned && (
                        <div className="raw-diff mono" title={item.raw_value}>
                          {item.raw_value}
                        </div>
                      )}
                      <div className="mono seq-extracted" title={item.sequence}>
                        {item.sequence || "—"}
                      </div>
                    </td>
                    <td>
                      {item.valid ? (
                        <span className="pill ok num">{item.length} aa</span>
                      ) : (
                        <span className="pill warn">{item.reason}</span>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="confirm-footer">
            <span className="card-sub num">
              {parsed.sequence_col} · {parsed.unique_valid_sequences} {lang === "en" ? "unique" : "条唯一序列"}
            </span>
            <button
              type="button"
              className={`confirm-btn${confirmed ? " confirmed" : ""}`}
              disabled={parsed.unique_valid_sequences === 0}
              onClick={onConfirmToggle}
            >
              {confirmed ? <CheckCircle2 size={15} /> : <Check size={15} />}
              {confirmed ? t.confirmedBtn : t.confirmBtn}
            </button>
          </div>
        </div>
      </div>
        </>
      )}
    </div>
  );
}
