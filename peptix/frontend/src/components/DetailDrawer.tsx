import { useEffect, useState } from "react";
import { Check, Copy, Sparkles, X } from "lucide-react";
import { UI_TEXT } from "../i18n";
import type { EndpointColumn, Lang, RankedRow } from "../types";

interface Props {
  lang: Lang;
  row: RankedRow | null;
  columns: EndpointColumn[];
  onClose: () => void;
  onOptimize?: (sequence: string) => void;
}

const AROMATIC = new Set(["F", "W", "Y"]);
const HYDROPHOBIC = new Set(["A", "V", "I", "L", "M", "F", "W", "Y"]);
const POS = new Set(["K", "R"]);
const NEG = new Set(["D", "E"]);

export function DetailDrawer({ lang, row, columns, onClose, onOptimize }: Props) {
  const [copied, setCopied] = useState(false);
  const [shown, setShown] = useState(false);

  useEffect(() => {
    if (!row) {
      setShown(false);
      return;
    }
    const raf = window.requestAnimationFrame(() => setShown(true));
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => {
      window.cancelAnimationFrame(raf);
      window.removeEventListener("keydown", onKey);
    };
  }, [row, onClose]);

  if (!row) return null;

  const t = UI_TEXT[lang];
  const residues = row.sequence.split("");
  const previewResidues = residues.slice(0, 120);
  const len = Math.max(1, residues.length);
  const hydroPct = Math.round((residues.filter((a) => HYDROPHOBIC.has(a)).length / len) * 100);
  const aromPct = Math.round((residues.filter((a) => AROMATIC.has(a)).length / len) * 100);
  const netCharge =
    residues.filter((a) => POS.has(a)).length - residues.filter((a) => NEG.has(a)).length;

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(row.sequence);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1500);
    } catch {
      // Clipboard blocked in restricted context
    }
  };

  return (
    <div className={`drawer-backdrop${shown ? " open" : ""}`} onClick={onClose} role="dialog" aria-modal="true">
      <div className="drawer-panel" onClick={(e) => e.stopPropagation()}>
        <div className="card-head" style={{ marginBottom: 0 }}>
          <div>
            <div className="card-sub">
              {t.drawerTitleSub(row.rank, row.original_row, row.length)}
            </div>
            <h3 className="card-title" style={{ marginTop: 2 }}>{row.display_id}</h3>
          </div>
          <div className="toolbar-group">
            {onOptimize && row.valid_sequence && (
              <button
                type="button"
                className="btn-secondary"
                onClick={() => onOptimize(row.sequence)}
              >
                <Sparkles size={13} color="var(--blue)" /> {t.optimizeSeqAction}
              </button>
            )}
            <button type="button" className="btn-secondary" onClick={handleCopy}>
              {copied ? <Check size={13} color="var(--green)" /> : <Copy size={13} />}
              {copied ? t.copiedSeq : t.copySeq}
            </button>
            <button
              type="button"
              className="btn-secondary"
              onClick={onClose}
              aria-label="Close"
              style={{ padding: "0 10px" }}
            >
              <X size={16} />
            </button>
          </div>
        </div>

        <div className="prop-grid">
          <div className="prop-box">
            <div className="field-label">{t.propHydro}</div>
            <div className="prop-val num">{hydroPct}%</div>
          </div>
          <div className="prop-box">
            <div className="field-label">{t.propAromatic}</div>
            <div className="prop-val num">{aromPct}%</div>
          </div>
          <div className="prop-box">
            <div className="field-label">{t.propCharge}</div>
            <div className="prop-val num">{netCharge > 0 ? `+${netCharge}` : netCharge}</div>
          </div>
          <div className="prop-box">
            <div className="field-label">{lang === "en" ? "Length" : "序列长度"}</div>
            <div className="prop-val num">{row.length} aa</div>
          </div>
        </div>

        <div>
          <div className="field-label" style={{ marginBottom: 6 }}>{t.residueLabel}</div>
          <div className="residue-strip">
            {previewResidues.map((aa, idx) => (
              <span
                key={idx}
                className={`aa-chip${AROMATIC.has(aa) ? " aromatic" : ""}`}
              >
                {aa}
              </span>
            ))}
            {residues.length > 120 && (
              <span className="card-sub" style={{ alignSelf: "center", paddingLeft: 4 }}>
                …{residues.length} aa
              </span>
            )}
          </div>
        </div>

        <div>
          <div className="field-label" style={{ marginBottom: 8 }}>{t.scoresSection}</div>
          <div className="unified-list-panel">
            {columns.map((col) => {
              const cell = row.scores[col.key];
              const ready = cell && cell.value !== null;
              const modTitle = lang === "en" ? col.module_title_en || col.module_title : col.module_title;
              const epLabel = lang === "en" ? col.label_en || col.label : col.label;
              const dirLabel = lang === "en" ? col.direction_label_en || col.direction_label : col.direction_label;
              const statusTxt = lang === "en"
                ? cell?.status_label_en || cell?.status_label
                : cell?.status_label;
              const fillPct = ready
                ? col.key.startsWith("F24:")
                  ? 55
                  : Math.max(4, Math.min(100, (col.direction === "asc" ? 1 - cell.value! : cell.value!) * 100))
                : 0;

              return (
                <div key={col.key} className="unified-list-row">
                  <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 10 }}>
                    <div>
                      <div style={{ fontWeight: 600, fontSize: 13 }}>
                        {modTitle}
                        {col.module_id === "F19" ? ` · ${epLabel}` : ""}
                      </div>
                      <div className="card-sub">
                        {dirLabel}
                        {col.auroc !== null ? ` · ${t.testAuroc(col.auroc)}` : ` · ${t.simTag}`}
                      </div>
                    </div>
                    <div style={{ textAlign: "right" }}>
                      {ready ? (
                        <span className="mono" style={{ fontSize: 15, fontWeight: 650 }}>
                          {cell.value!.toFixed(4)}
                        </span>
                      ) : (
                        <span className="pill warn">{statusTxt || "—"}</span>
                      )}
                    </div>
                  </div>
                  {ready && (
                    <div className="mini-bar-track" style={{ maxWidth: "100%", marginTop: 6 }}>
                      <div className="mini-bar-fill" style={{ width: `${fillPct}%` }} />
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </div>

        {row.benchmark_matches.length > 0 && (
          <div>
            <div className="field-label" style={{ marginBottom: 6 }}>{t.benchSection}</div>
            <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
              {row.benchmark_matches.map((hit, idx) => (
                <div
                  key={idx}
                  style={{
                    padding: "8px 10px",
                    borderRadius: 10,
                    background: "var(--green-soft)",
                    fontSize: 12,
                  }}
                >
                  {lang === "en" ? hit.endpoint_label_en || hit.endpoint_label : hit.endpoint_label} ·{" "}
                  {lang === "en" ? hit.label_en || hit.label : hit.label}
                  {hit.reference ? ` · ${hit.reference}` : ""}
                </div>
              ))}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
