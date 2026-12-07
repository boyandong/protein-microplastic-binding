import { Ban, Check } from "lucide-react";
import { UI_TEXT } from "../i18n";
import type { DirectionMeta, Lang, ModuleCompatibility } from "../types";
import { Tooltip } from "./Tooltip";

interface Props {
  lang: Lang;
  directions: DirectionMeta[];
  selected: string[];
  compatibility?: Record<string, ModuleCompatibility>;
  encoderConfigured: boolean;
  hasTable: boolean;
  onToggle: (id: string) => void;
  onSelectAll: () => void;
  onClear: () => void;
}

export function DirectionGrid({
  lang,
  directions,
  selected,
  compatibility,
  encoderConfigured,
  hasTable,
  onToggle,
  onSelectAll,
  onClear,
}: Props) {
  const t = UI_TEXT[lang];
  const selectedSet = new Set(selected);

  const availableIds = directions
    .filter((d) => {
      if (!encoderConfigured) return false;
      const c = compatibility?.[d.id];
      return !(hasTable && c && !c.runnable);
    })
    .map((d) => d.id);

  const selectedAvailableCount = availableIds.filter((id) => selectedSet.has(id)).length;

  return (
    <div>
      <div className="card-head">
        <div className="toolbar-group">
          <h2 className="card-title">{t.dirTitle}</h2>
          <span className="card-sub num">
            {t.selectedCount(selectedAvailableCount, availableIds.length)}
          </span>
        </div>
        <div className="toolbar-group">
          <button type="button" className="btn-ghost" onClick={onSelectAll}>
            {t.selectAll}
          </button>
          <button type="button" className="btn-ghost" onClick={onClear}>
            {t.clearAll}
          </button>
        </div>
      </div>

      <div className="directions-grid" role="group" aria-label={t.dirTitle}>
        {directions.map((dir) => {
          const compat = compatibility?.[dir.id];
          let unavailableReason = "";
          if (!encoderConfigured) {
            unavailableReason = t.reasonNoEncoder;
          } else if (hasTable && compat && !compat.runnable) {
            unavailableReason = lang === "en" ? compat.reason_en : compat.reason_zh;
          }

          const isUnavailable = Boolean(unavailableReason);
          const isSelected = !isUnavailable && selectedSet.has(dir.id);
          const [low, high] = dir.training_length;
          const lengthText = low === high ? `${low} aa` : `${low}–${high} aa`;
          const title = lang === "en" ? dir.title_en || dir.name_en : dir.title;
          const groupLabel = lang === "en" ? dir.group_en || dir.group : dir.group;
          const dirLabel = lang === "en" ? dir.direction_label_en || dir.direction_label : dir.direction_label;
          const partialBadge =
            !isUnavailable &&
            hasTable &&
            compat &&
            compat.total_valid > 0 &&
            compat.applicable_count < compat.total_valid
              ? t.applicableBadge(compat.applicable_count, compat.total_valid)
              : "";

          const button = (
            <button
              type="button"
              className={`dir-tile${isSelected ? " selected" : ""}${isUnavailable ? " unavailable" : ""}`}
              onClick={() => {
                if (!isUnavailable) onToggle(dir.id);
              }}
              aria-pressed={isSelected}
              aria-disabled={isUnavailable}
            >
              <div className="dir-top">
                <span className="dir-code-wrap">
                  <span className="accent-dot" aria-hidden="true" />
                  <span className="dir-code">{groupLabel}</span>
                </span>
                {isUnavailable ? (
                  <span className="dir-ban" aria-hidden="true">
                    <Ban size={12} />
                  </span>
                ) : (
                  <span className="dir-check" aria-hidden="true">
                    <Check size={12} strokeWidth={2.5} />
                  </span>
                )}
              </div>
              <div className="dir-title">{title}</div>
              <div className="dir-meta">
                <span>
                  {lengthText}
                  {dir.excluded_residues.length
                    ? ` · ${t.noDirResidue(dir.excluded_residues.join("/"))}`
                    : ""}
                </span>
                {partialBadge ? (
                  <span className="partial-tag num">{partialBadge}</span>
                ) : (
                  <span>{isUnavailable ? t.unavailableBadge : dirLabel}</span>
                )}
              </div>
            </button>
          );

          return isUnavailable ? (
            <Tooltip key={dir.id} content={unavailableReason} className="tooltip-block">
              {button}
            </Tooltip>
          ) : (
            <div key={dir.id} className="tile-slot">
              {button}
            </div>
          );
        })}
      </div>
    </div>
  );
}
