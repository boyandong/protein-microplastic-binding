import { useState } from "react";
import { ExternalLink, Search } from "lucide-react";
import { UI_TEXT } from "../i18n";
import type { DirectionMeta, Lang, PlannedDirection } from "../types";

interface Props {
  lang: Lang;
  directions: DirectionMeta[];
  planned: PlannedDirection[];
}

export function DirectionsGuideView({ lang, directions, planned }: Props) {
  const t = UI_TEXT[lang];
  const [query, setQuery] = useState("");
  const needle = query.trim().toLowerCase();

  const filtered = directions.filter((d) =>
    !needle ||
    `${d.id} ${d.title} ${d.title_en || ""} ${d.name_en} ${d.group} ${d.summary} ${d.summary_en || ""}`
      .toLowerCase()
      .includes(needle)
  );

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 18 }}>
      <section className="card">
        <div className="card-head">
          <h2 className="card-title">{t.guideTitle}</h2>
          <div style={{ position: "relative", minWidth: 220 }}>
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
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder={t.guideSearch}
            />
          </div>
        </div>

        <div className="table-scroll" style={{ display: "block" }}>
          <table className="rank-table">
            <thead>
              <tr>
                <th>{t.guideName}</th>
                <th>{t.guideLen}</th>
                <th>{t.guideOrder}</th>
                <th>{t.guideMetric}</th>
                <th>{t.guideNotes}</th>
              </tr>
            </thead>
            <tbody>
              {filtered.map((d) => {
                const [low, high] = d.training_length;
                const lenStr = low === high ? `${low} aa` : `${low}–${high} aa`;
                const title = lang === "en" ? d.title_en || d.name_en : d.title;
                const summary = lang === "en" ? d.summary_en || d.summary : d.summary;
                const note = lang === "en" ? d.note_en || d.note : d.note;
                const dirLabel = lang === "en" ? d.direction_label_en || d.direction_label : d.direction_label;

                return (
                  <tr key={d.id} style={{ cursor: "default" }}>
                    <td>
                      <div style={{ fontWeight: 600, display: "flex", alignItems: "center", gap: 6 }}>
                        <span className={`accent-dot accent-${d.accent || "blue"}`} />
                        {title}
                      </div>
                      <div className="card-sub">{summary}</div>
                    </td>
                    <td className="num">
                      {lenStr}
                      {d.excluded_residues.length ? (
                        <div className="card-sub">
                          {t.withoutPrefix}
                          {d.excluded_residues.join("/")}
                        </div>
                      ) : null}
                    </td>
                    <td>
                      <span className="pill muted">{dirLabel}</span>
                    </td>
                    <td className="num">
                      {d.endpoints.map((ep) => {
                        const epLabel = lang === "en" ? ep.label_en || ep.label : ep.label;
                        return (
                          <div key={ep.key} style={{ fontSize: 12 }}>
                            {ep.auroc !== null
                              ? `${d.id === "F19" ? epLabel + " " : ""}AUROC ${ep.auroc.toFixed(3)} (n=${ep.test_n})`
                              : t.simTag}
                          </div>
                        );
                      })}
                    </td>
                    <td>
                      <div style={{ fontSize: 12, color: "var(--ink-secondary)", maxWidth: 300 }}>
                        {note}
                      </div>
                      {d.source.startsWith("https://") && (
                        <a
                          href={d.source}
                          target="_blank"
                          rel="noopener noreferrer"
                          style={{
                            display: "inline-flex",
                            alignItems: "center",
                            gap: 4,
                            fontSize: 11,
                            color: "var(--blue)",
                            textDecoration: "none",
                            marginTop: 4,
                          }}
                        >
                          {t.sourceLink} <ExternalLink size={11} />
                        </a>
                      )}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      <section className="card">
        <div className="card-head">
          <h3 className="card-title">{t.plannedTitle(planned.length)}</h3>
        </div>
        <div className="quick-row" style={{ marginTop: 0 }}>
          {planned.map((p) => (
            <span key={p.id} className="pill muted">
              {lang === "en" ? p.name_en : p.title}
            </span>
          ))}
        </div>
      </section>
    </div>
  );
}
