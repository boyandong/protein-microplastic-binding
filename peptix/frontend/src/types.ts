export type Lang = "zh" | "en";

export interface EndpointMeta {
  key: string;
  endpoint: string;
  label: string;
  label_en?: string;
  direction: "asc" | "desc";
  direction_label: string;
  direction_label_en?: string;
  auroc: number | null;
  average_precision?: number | null;
  test_n: number | null;
  positives: number | null;
  value_type: "uncalibrated_classifier_score" | "simulation_proxy";
}

export interface DirectionMeta {
  id: string;
  title: string;
  title_en?: string;
  name_en: string;
  group: string;
  group_en?: string;
  accent?: string;
  summary: string;
  summary_en?: string;
  note: string;
  note_en?: string;
  model_id: string;
  target: string | null;
  training_length: [number, number];
  excluded_residues: string[];
  default_direction: "asc" | "desc";
  direction_label: string;
  direction_label_en?: string;
  source: string;
  endpoints: EndpointMeta[];
}

export interface PlannedDirection {
  id: string;
  title: string;
  name_en: string;
  model_status: string;
  data_status: string;
}

export interface SampleMeta {
  id: string;
  name: string;
  name_en?: string;
  description: string;
  description_en?: string;
  available: boolean;
}

export interface CatalogResponse {
  app_name: string;
  active_count: number;
  total_catalog_count: number;
  directions: DirectionMeta[];
  planned_directions: PlannedDirection[];
  samples: SampleMeta[];
}

export interface HealthResponse {
  status: string;
  app: string;
  encoder_configured: boolean;
  encoder_loaded: boolean;
  active_directions: number;
  cached_sequences: number;
  public_mode?: boolean;
  max_optimize_variants?: number;
  max_batch_sequences?: number;
  max_queued_jobs?: number;
  queue_depth?: number;
  deepseek_env_configured?: boolean;
  deepseek_default_model?: string;
  deepseek_default_base_url?: string;
}

export interface DeepSeekConfig {
  apiKey: string;
  baseUrl: string;
  model: string;
}

export interface RawPreviewRow {
  row_index: number;
  excel_row: number;
  cells: string[];
}

export interface RawPreviewGrid {
  header_row: number;
  data_start_row: number;
  total_cols: number;
  truncated_cols?: number;
  col_letters: string[];
  rows: RawPreviewRow[];
}

export interface ExtractedPreviewRow {
  excel_row: number;
  id: string;
  raw_value: string;
  sequence: string;
  length: number;
  valid: boolean;
  reason: string;
  cleaned: boolean;
}

export interface ModuleCompatibility {
  runnable: boolean;
  applicable_count: number;
  total_valid: number;
  reason_zh: string;
  reason_en: string;
}

export interface ParsedTable {
  table_id: string;
  filename: string;
  sheets: string[];
  selected_sheet: string;
  headers: string[];
  sequence_col: string;
  sequence_col_idx: number;
  id_col: string;
  id_col_idx: number | null;
  header_row: number;
  data_start_row: number;
  extraction_mode: "direct" | "strip_modifications";
  detection_source: "deepseek" | "heuristic" | "manual" | "fasta";
  detection_reason: string;
  detection_reason_en: string;
  llm?: {
    status: string;
    error: string;
    model?: string;
  };
  total_rows: number;
  valid_rows: number;
  unique_valid_sequences: number;
  invalid_rows: number;
  invalid_samples: Array<{ row: number; value: string; reason: string }>;
  preview: Array<Record<string, string>>;
  raw_preview?: RawPreviewGrid;
  extracted_preview?: ExtractedPreviewRow[];
  module_compatibility?: Record<string, ModuleCompatibility>;
}

export interface EndpointColumn {
  key: string;
  module_id: string;
  module_title: string;
  module_title_en?: string;
  accent?: string;
  endpoint: string;
  label: string;
  label_en?: string;
  direction: "asc" | "desc";
  direction_label: string;
  direction_label_en?: string;
  auroc: number | null;
}

export interface ScoreCell {
  value: number | null;
  status: string;
  status_label: string;
  status_label_en?: string;
}

export interface BenchmarkMatch {
  module_id: string;
  endpoint: string;
  endpoint_label: string;
  endpoint_label_en?: string;
  label: string;
  label_en?: string;
  evidence_type: string;
  reference: string | null;
}

export type OptimizeMode = "sub1" | "indel1" | "indel1_sub1";

export interface EditOp {
  op: "sub" | "ins" | "del";
  pos?: number;
  gap?: number;
  from?: string;
  to?: string;
}

export interface OptimizeModeInfo {
  runnable: boolean;
  variant_count: number;
  estimated_seconds: number;
  reason_zh: string;
  reason_en: string;
}

export interface OptimizeModuleCompat {
  runnable: boolean;
  reason_zh: string;
  reason_en: string;
}

export interface OptimizePreviewResponse {
  sequence: string;
  length: number;
  max_variants?: number;
  modes: Record<OptimizeMode, OptimizeModeInfo>;
  module_compatibility: Record<string, OptimizeModuleCompat>;
}

export interface RankedRow {
  original_row: number;
  display_id: string;
  sequence: string;
  length: number;
  valid_sequence: boolean;
  contains_cp: boolean;
  scores: Record<string, ScoreCell>;
  benchmark_matches: BenchmarkMatch[];
  applicable_endpoints: number;
  total_endpoints: number;
  overall_status_label: string;
  overall_status_label_en?: string;
  rank: number | null;
  composite_score: number | null;
  composite_coverage: number;
  sort_applicable: boolean;
  edit_kind?: string;
  edit_label?: string;
  edit_ops?: EditOp[];
  highlight_indices?: number[];
  del_marker_index?: number | null;
  deltas?: Record<string, { delta: number; favorable_delta: number }>;
  improved?: boolean;
}

export interface RankedResult {
  selected_modules: string[];
  endpoint_columns: EndpointColumn[];
  unique_valid_count: number;
  total_row_count: number;
  sort_by: string;
  sort_order: "asc" | "desc";
  total_count: number;
  filtered_count: number;
  applicable_count: number;
  improved_count?: number;
  seed_composite_score?: number | null;
  seed_row?: RankedRow | null;
  mode?: OptimizeMode | "multi";
  modes?: OptimizeMode[];
  page: number;
  page_size: number;
  total_pages: number;
  rows: RankedRow[];
}

export interface JobResponse {
  job_id: string;
  status: "queued" | "running" | "completed" | "failed" | "cancelled";
  stage: string;
  completed: number;
  total: number;
  percent: number;
  queue_position?: number;
  error: string | null;
  result: RankedResult | null;
}
