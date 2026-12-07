"""Thread-safe batched ESM-2 feature extraction and 13-direction inference engine."""
from __future__ import annotations

from collections import OrderedDict, defaultdict
from hashlib import file_digest
import json
from pathlib import Path
import sys
import threading
from typing import Any, Callable

import numpy as np
import torch
from safetensors.torch import load_file

from . import DEFAULT_ENCODER_DIR, PLATFORM_ROOT, PSBINDER_SRC
from .catalog import (
    ACTIVE_ORDER,
    ENDPOINT_LABELS,
    ENDPOINT_LABELS_EN,
    build_catalog,
    load_registries,
    load_report,
)
from .excel_io import extract_sequence, is_canonical

MAX_FEATURE_CACHE = 150000


class JobCancelledError(RuntimeError):
    """Raised when an in-flight encoding/scoring job is cancelled by the user."""


def _ensure_import_paths() -> None:
    for path in (str(PLATFORM_ROOT), str(PSBINDER_SRC)):
        if path not in sys.path:
            sys.path.insert(0, path)


def _verified(path: Path, expected_sha256: str) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"缺少本地模型资产：{path.name}。请参阅 peptix/README.md 配置 PEPTIX_PLATFORM_ROOT。")
    with path.open("rb") as stream:
        actual = file_digest(stream, "sha256").hexdigest()
    if actual != expected_sha256:
        raise ValueError(f"模型资产校验失败：{path.name}")
    return path


def _status_labels(status: str, module_cfg: dict[str, Any]) -> tuple[str, str]:
    low, high = module_cfg["training_length"]
    if status == "ready":
        return "适用", "Ready"
    if status == "outside_training_length":
        return f"超出长度 ({low}–{high} aa)", f"Length ({low}–{high} aa)"
    if status == "outside_training_domain":
        return "需为 12 aa 且不含 C/P", "12 aa & no C/P"
    if status == "encoder_required":
        return "未配置编码器", "Encoder needed"
    return status, status


class PeptixEngine:
    """Loads frozen ESM-2 + 13 verified task heads once and scores peptide batches efficiently."""

    def __init__(self, encoder_dir: Path | None = None, device: str = "cpu") -> None:
        self.encoder_dir = Path(encoder_dir) if encoder_dir else (
            DEFAULT_ENCODER_DIR if DEFAULT_ENCODER_DIR.exists() else None
        )
        self.device = device
        self._lock = threading.Lock()
        self._scorer = None
        self._classifiers: dict[str, tuple[torch.Tensor, torch.Tensor, dict[str, list[torch.nn.Module]], dict[str, Any]]] = {}
        self._evidence: dict[str, dict[str, list[dict[str, Any]]]] = {}
        self._feature_cache: OrderedDict[str, torch.Tensor] = OrderedDict()
        self._catalog = build_catalog()
        self._direction_map = {d["id"]: d for d in self._catalog["directions"]}

    def health(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "app": "Peptix",
            "encoder_configured": self.encoder_dir is not None and self.encoder_dir.exists(),
            "encoder_loaded": self._scorer is not None,
            "active_directions": len(ACTIVE_ORDER),
            "cached_sequences": len(self._feature_cache),
        }

    def catalog(self) -> dict[str, Any]:
        return self._catalog

    def _get_scorer(self):
        if self._scorer is not None:
            return self._scorer
        if self.encoder_dir is None or not self.encoder_dir.exists():
            raise RuntimeError("未找到本地 ESM-2 编码器权重目录")
        with self._lock:
            if self._scorer is None:
                _ensure_import_paths()
                from psbinder.ranking import Scorer

                self._scorer = Scorer(self.encoder_dir, self.device)
        return self._scorer

    def _get_classifier(self, module_id: str):
        if module_id in self._classifiers:
            return self._classifiers[module_id]
        with self._lock:
            if module_id in self._classifiers:
                return self._classifiers[module_id]
            _ensure_import_paths()
            from train_f19 import classifier

            _, cls_registry = load_registries()
            model = cls_registry[module_id]
            report_path = PLATFORM_ROOT / model["report"]
            report = load_report(model["report"])
            with np.load(_verified(report_path.parent / "scaler.npz", report["scaler_sha256"]), allow_pickle=False) as sc:
                mean = torch.from_numpy(sc["mean"]).float()
                std = torch.from_numpy(sc["std"]).float()
            endpoints: dict[str, list[torch.nn.Module]] = {}
            for ep_name, ep_data in report["endpoints"].items():
                heads = []
                for entry in ep_data["models"]:
                    head = classifier(480).eval()
                    head.load_state_dict(load_file(_verified(report_path.parent / entry["file"], entry["sha256"])))
                    heads.append(head)
                endpoints[ep_name] = heads
            self._classifiers[module_id] = (mean, std, endpoints, report)
            return self._classifiers[module_id]

    def _get_evidence_index(self, module_id: str) -> dict[str, list[dict[str, Any]]]:
        if module_id in self._evidence:
            return self._evidence[module_id]
        if module_id == "F24":
            self._evidence[module_id] = {}
            return {}
        with self._lock:
            if module_id in self._evidence:
                return self._evidence[module_id]
            _, cls_registry = load_registries()
            model = cls_registry[module_id]
            report_path = PLATFORM_ROOT / model["report"]
            report = load_report(model["report"])
            if module_id == "F19":
                ing_path = PLATFORM_ROOT / "datasets" / "anoxpepred_p70" / "ingestion_report.json"
                ing = json.loads(ing_path.read_text(encoding="utf-8"))
                bundle_path = ing_path.parent / "bundle.json"
                expected = ing["bundle_sha256"]
            else:
                bundle_path = report_path.parent / "bundle.json"
                expected = report["files"]["bundle.json"]
            bundle = json.loads(_verified(bundle_path, expected).read_text(encoding="utf-8"))
            sequences = {row["peptide_id"]: row["sequence"] for row in bundle["peptides"]}
            refs = {item["source_id"]: item["citation"] for item in bundle["sources"]}
            by_seq: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for rec in bundle["observations"]:
                exp_id = rec["experiment_id"]
                if exp_id in sequences:
                    ev = rec["evidence"]
                    by_seq[sequences[exp_id]].append(
                        {
                            "module_id": module_id,
                            "endpoint": rec["endpoint"],
                            "endpoint_label": ENDPOINT_LABELS.get(rec["endpoint"], rec["endpoint"]),
                            "endpoint_label_en": ENDPOINT_LABELS_EN.get(rec["endpoint"], rec["endpoint"]),
                            "label": {"positive": "阳性", "negative": "阴性"}.get(ev["label_status"], ev["label_status"]),
                            "label_en": {"positive": "Positive", "negative": "Negative"}.get(ev["label_status"], ev["label_status"]),
                            "evidence_type": ev["type"],
                            "reference": refs.get(ev.get("assay_reference") or ev["source_id"]),
                        }
                    )
            self._evidence[module_id] = dict(by_seq)
            return self._evidence[module_id]

    def _encode_unique(
        self,
        unique_sequences: list[str],
        progress_cb: Callable[[str, int, int], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> dict[str, torch.Tensor]:
        missing = [seq for seq in unique_sequences if seq not in self._feature_cache]
        total = len(unique_sequences)
        done = total - len(missing)
        if progress_cb:
            progress_cb("encoding", done, total)

        if missing:
            scorer = self._get_scorer()
            missing_sorted = sorted(missing, key=lambda s: (len(s), s))
            idx = 0
            while idx < len(missing_sorted):
                if cancel_check and cancel_check():
                    raise JobCancelledError("任务已取消")
                batch: list[str] = []
                max_len = 0
                while idx < len(missing_sorted):
                    cand = missing_sorted[idx]
                    next_max = max(max_len, len(cand) + 2)
                    if batch and (len(batch) >= 128 or (len(batch) + 1) * next_max > 4096):
                        break
                    batch.append(cand)
                    max_len = next_max
                    idx += 1

                with torch.inference_mode():
                    tokens = scorer.tokenizer(
                        batch, padding=True, return_tensors="pt", return_special_tokens_mask=True,
                    )
                    special = tokens.pop("special_tokens_mask").to(scorer.device).bool()
                    tokens = {k: v.to(scorer.device) for k, v in tokens.items()}
                    mask = tokens["attention_mask"].bool() & ~special
                    counts = mask.sum(1, keepdim=True)
                    if counts.flatten().tolist() != list(map(len, batch)):
                        raise ValueError("序列分词长度异常")
                    hidden = scorer.encoder(**tokens).last_hidden_state
                    feats = ((hidden * mask.unsqueeze(-1)).sum(1) / counts).detach().cpu().float()
                if not torch.isfinite(feats).all():
                    raise ValueError("编码器输出非有限数值")

                with self._lock:
                    for seq, vec in zip(batch, feats):
                        self._feature_cache[seq] = vec
                        self._feature_cache.move_to_end(seq)
                        if len(self._feature_cache) > MAX_FEATURE_CACHE:
                            self._feature_cache.popitem(last=False)

                done += len(batch)
                if progress_cb:
                    progress_cb("encoding", done, total)

        with self._lock:
            return {seq: self._feature_cache[seq] for seq in unique_sequences}

    def _module_applicability(self, module_id: str, seq: str) -> str:
        cfg = self._direction_map[module_id]
        if module_id == "F24":
            if len(seq) != 12 or ("C" in seq or "P" in seq):
                return "outside_training_domain"
            return "ready"
        low, high = cfg["training_length"]
        return "ready" if low <= len(seq) <= high else "outside_training_length"

    def compatibility_for_sequences(
        self,
        unique_valid_sequences: list[str],
        sequence_col: str = "",
    ) -> dict[str, dict[str, Any]]:
        """Evaluate which of the 13 directions can run on the currently extracted sequences."""
        encoder_ok = self.encoder_dir is not None and self.encoder_dir.exists()
        total_valid = len(unique_valid_sequences)
        lengths = [len(s) for s in unique_valid_sequences]
        min_len = min(lengths) if lengths else 0
        max_len = max(lengths) if lengths else 0
        len_span = f"{min_len} aa" if min_len == max_len else f"{min_len}–{max_len} aa"
        len12 = [s for s in unique_valid_sequences if len(s) == 12]

        compat: dict[str, dict[str, Any]] = {}
        for mid in ACTIVE_ORDER:
            cfg = self._direction_map[mid]
            if not encoder_ok:
                compat[mid] = {
                    "runnable": False,
                    "applicable_count": 0,
                    "total_valid": total_valid,
                    "reason_zh": "未找到本地 ESM-2 编码器目录，暂时无法运行模型",
                    "reason_en": "Local ESM-2 encoder directory is missing.",
                }
                continue
            if total_valid == 0:
                col_hint = f"「{sequence_col}」" if sequence_col else ""
                compat[mid] = {
                    "runnable": False,
                    "applicable_count": 0,
                    "total_valid": 0,
                    "reason_zh": f"当前选中的列{col_hint}未检测到有效标准氨基酸序列（1–1022 aa）",
                    "reason_en": f"No valid canonical amino-acid sequences found in {sequence_col or 'selected column'}.",
                }
                continue

            applicable_count = sum(
                1 for seq in unique_valid_sequences if self._module_applicability(mid, seq) == "ready"
            )
            if applicable_count > 0:
                compat[mid] = {
                    "runnable": True,
                    "applicable_count": applicable_count,
                    "total_valid": total_valid,
                    "reason_zh": "",
                    "reason_en": "",
                }
                continue

            if mid == "F24":
                if not len12:
                    reason_zh = f"{cfg['title']}仅支持恰好 12 aa 且不含 C/P 的序列；当前 {total_valid} 条序列长度为 {len_span}"
                    reason_en = f"{cfg['title_en']} requires exact 12 aa without C/P; current sequences span {len_span}."
                else:
                    reason_zh = f"{cfg['title']}仅支持不含 C/P 的 12 aa 序列；当前 {len(len12)} 条 12 肽均含半胱氨酸(C)或脯氨酸(P)"
                    reason_en = f"{cfg['title_en']} excludes C/P; all {len(len12)} 12-mers contain C or P."
            else:
                low, high = cfg["training_length"]
                reason_zh = (
                    f"{cfg['title']}仅支持 {low}–{high} aa；"
                    f"当前 {total_valid} 条有效序列长度为 {len_span}，均超出适用范围"
                )
                reason_en = (
                    f"{cfg['title_en']} supports {low}–{high} aa; "
                    f"current {total_valid} sequence(s) span {len_span}."
                )
            compat[mid] = {
                "runnable": False,
                "applicable_count": 0,
                "total_valid": total_valid,
                "reason_zh": reason_zh,
                "reason_en": reason_en,
            }
        return compat

    def score_records(
        self,
        records: list[dict[str, Any]],
        selected_modules: list[str],
        *,
        sequence_col: str,
        id_col: str = "",
        extraction_mode: str = "direct",
        row_numbers: list[int] | None = None,
        progress_cb: Callable[[str, int, int], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        """Score a parsed list of records across the chosen equal directions."""
        if not selected_modules:
            raise ValueError("请至少选择一个分析方向")
        unknown = [m for m in selected_modules if m not in self._direction_map]
        if unknown:
            raise ValueError("未知方向编号：" + ", ".join(unknown))

        ordered_modules = [m for m in ACTIVE_ORDER if m in set(selected_modules)]
        endpoint_columns: list[dict[str, Any]] = []
        for mid in ordered_modules:
            d = self._direction_map[mid]
            for ep in d["endpoints"]:
                endpoint_columns.append(
                    {
                        "key": ep["key"],
                        "module_id": mid,
                        "module_title": d["title"],
                        "module_title_en": d["title_en"],
                        "accent": d["accent"],
                        "endpoint": ep["endpoint"],
                        "label": ep["label"],
                        "label_en": ep["label_en"],
                        "direction": ep["direction"],
                        "direction_label": ep["direction_label"],
                        "direction_label_en": ep["direction_label_en"],
                        "auroc": ep.get("auroc"),
                    }
                )

        normalized_rows: list[dict[str, Any]] = []
        unique_valid: list[str] = []
        seen_valid: set[str] = set()
        for idx, raw_row in enumerate(records, 1):
            excel_row = row_numbers[idx - 1] if row_numbers and idx - 1 < len(row_numbers) else idx
            seq = extract_sequence(raw_row.get(sequence_col, ""), extraction_mode)
            display_id = str(raw_row.get(id_col, "")).strip() if id_col else ""
            if not display_id:
                display_id = f"Seq_{excel_row}"
            valid = is_canonical(seq)
            if valid and seq not in seen_valid:
                seen_valid.add(seq)
                unique_valid.append(seq)
            row_payload: dict[str, Any] = {
                "original_row": excel_row,
                "display_id": display_id,
                "sequence": seq,
                "length": len(seq),
                "valid_sequence": valid,
                "contains_cp": ("C" in seq or "P" in seq) if valid else False,
            }
            for opt_key in ("edit_kind", "edit_label", "edit_ops", "highlight_indices", "del_marker_index"):
                if opt_key in raw_row:
                    row_payload[opt_key] = raw_row[opt_key]
            normalized_rows.append(row_payload)

        if not unique_valid:
            raise ValueError("未检测到可编码的标准氨基酸序列")

        seq_to_vec = self._encode_unique(
            unique_valid,
            progress_cb=progress_cb,
            cancel_check=cancel_check,
        )

        if progress_cb:
            progress_cb("scoring", 0, len(ordered_modules))

        # Vectorized module scoring across applicable unique sequences.
        unique_scores: dict[str, dict[str, dict[str, Any]]] = {seq: {} for seq in unique_valid}
        unique_matches: dict[str, list[dict[str, Any]]] = {seq: [] for seq in unique_valid}

        for m_idx, mid in enumerate(ordered_modules, 1):
            if cancel_check and cancel_check():
                raise JobCancelledError("任务已取消")
            cfg = self._direction_map[mid]
            ev_index = self._get_evidence_index(mid)
            ready_seqs: list[str] = []
            for seq in unique_valid:
                if seq in ev_index:
                    unique_matches[seq].extend(ev_index[seq])
                status = self._module_applicability(mid, seq)
                if status == "ready":
                    ready_seqs.append(seq)
                else:
                    label_zh, label_en = _status_labels(status, cfg)
                    for ep in cfg["endpoints"]:
                        unique_scores[seq][ep["key"]] = {
                            "value": None,
                            "status": status,
                            "status_label": label_zh,
                            "status_label_en": label_en,
                        }

            if ready_seqs:
                feat_mat = torch.stack([seq_to_vec[s] for s in ready_seqs], dim=0)
                if mid == "F24":
                    scorer = self._get_scorer()
                    with torch.inference_mode():
                        x = ((feat_mat.to(scorer.device) - scorer.mean) / scorer.std).unsqueeze(1)
                        material = torch.full((len(ready_seqs),), scorer.material, device=scorer.device, dtype=torch.long)
                        preds = torch.stack([head(x, material) for head in scorer.heads], dim=1).mean(dim=1).cpu().numpy()
                    ep_key = cfg["endpoints"][0]["key"]
                    for seq, val in zip(ready_seqs, preds):
                        unique_scores[seq][ep_key] = {
                            "value": float(val),
                            "status": "ready",
                            "status_label": "适用",
                            "status_label_en": "Ready",
                        }
                else:
                    mean, std, endpoints, _report = self._get_classifier(mid)
                    x = (feat_mat - mean) / std
                    with torch.inference_mode():
                        for ep_name, heads in endpoints.items():
                            preds = torch.stack([head(x).sigmoid() for head in heads], dim=0).mean(dim=0).numpy()
                            ep_key = f"{mid}:{ep_name}"
                            for seq, val in zip(ready_seqs, preds):
                                unique_scores[seq][ep_key] = {
                                    "value": float(val),
                                    "status": "ready",
                                    "status_label": "适用",
                                    "status_label_en": "Ready",
                                }

            if progress_cb:
                progress_cb("scoring", m_idx, len(ordered_modules))

        scored_rows: list[dict[str, Any]] = []
        for row in normalized_rows:
            if not row["valid_sequence"]:
                scores = {
                    ep["key"]: {
                        "value": None,
                        "status": "invalid_sequence",
                        "status_label": "无效序列",
                        "status_label_en": "Invalid",
                    }
                    for ep in endpoint_columns
                }
                scored_rows.append(
                    {
                        **row,
                        "scores": scores,
                        "benchmark_matches": [],
                        "applicable_endpoints": 0,
                        "total_endpoints": len(endpoint_columns),
                        "overall_status_label": "无效序列",
                        "overall_status_label_en": "Invalid",
                    }
                )
                continue

            seq = row["sequence"]
            scores = unique_scores[seq]
            ready_count = sum(1 for ep in endpoint_columns if scores[ep["key"]]["value"] is not None)
            if ready_count == len(endpoint_columns):
                overall = "全部适用"
                overall_en = "All Ready"
            elif ready_count > 0:
                overall = f"部分适用 ({ready_count}/{len(endpoint_columns)})"
                overall_en = f"Partial ({ready_count}/{len(endpoint_columns)})"
            else:
                overall = "超出适用域"
                overall_en = "Out of Domain"

            scored_rows.append(
                {
                    **row,
                    "scores": scores,
                    "benchmark_matches": unique_matches[seq],
                    "applicable_endpoints": ready_count,
                    "total_endpoints": len(endpoint_columns),
                    "overall_status_label": overall,
                    "overall_status_label_en": overall_en,
                }
            )

        return {
            "selected_modules": ordered_modules,
            "endpoint_columns": endpoint_columns,
            "unique_valid_count": len(unique_valid),
            "total_row_count": len(normalized_rows),
            "rows": scored_rows,
        }
