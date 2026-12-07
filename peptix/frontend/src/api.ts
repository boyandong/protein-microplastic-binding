import type {
  CatalogResponse,
  DeepSeekConfig,
  EndpointColumn,
  HealthResponse,
  JobResponse,
  Lang,
  OptimizeMode,
  OptimizePreviewResponse,
  ParsedTable,
  RankedRow,
} from "./types";

const DS_STORAGE_KEY = "peptix_deepseek_cfg";
const API_BASE_STORAGE_KEY = "peptix_api_base_url";

export function isNativeAppRuntime(): boolean {
  try {
    const cap = (window as unknown as { Capacitor?: { isNativePlatform?: () => boolean } }).Capacitor;
    if (cap?.isNativePlatform?.()) return true;
    const proto = window.location.protocol;
    if (proto === "capacitor:" || proto === "file:") return true;
  } catch {
    // ignore
  }
  return false;
}

export function normalizeBaseUrl(raw: string): string {
  const trimmed = raw.trim().replace(/\/+$/, "");
  if (!trimmed) return "";
  if (/^https?:\/\//i.test(trimmed)) return trimmed;
  return `https://${trimmed}`;
}

export function getApiBaseUrl(): string {
  try {
    const saved = localStorage.getItem(API_BASE_STORAGE_KEY);
    if (saved) return normalizeBaseUrl(saved);
  } catch {
    // ignore
  }
  if (!isNativeAppRuntime()) return "";
  const envBase = (import.meta as unknown as { env?: Record<string, string> }).env?.VITE_API_BASE_URL || "";
  return normalizeBaseUrl(envBase);
}

export function setApiBaseUrl(url: string): void {
  try {
    const normalized = normalizeBaseUrl(url);
    if (normalized) {
      localStorage.setItem(API_BASE_STORAGE_KEY, normalized);
    } else {
      localStorage.removeItem(API_BASE_STORAGE_KEY);
    }
  } catch {
    // ignore
  }
}

export function apiUrl(path: string): string {
  if (/^https?:\/\//i.test(path)) return path;
  const base = isNativeAppRuntime() || path.startsWith("/api/") ? getApiBaseUrl() : "";
  if (!base) return path;
  return `${base}${path.startsWith("/") ? path : `/${path}`}`;
}

export function loadDeepSeekConfig(): DeepSeekConfig {
  try {
    const raw = localStorage.getItem(DS_STORAGE_KEY);
    if (raw) {
      const parsed = JSON.parse(raw);
      return {
        apiKey: String(parsed.apiKey || ""),
        baseUrl: String(parsed.baseUrl || "https://api.deepseek.com"),
        model: String(parsed.model || "deepseek-chat"),
      };
    }
  } catch {
    // ignore storage restriction
  }
  return { apiKey: "", baseUrl: "https://api.deepseek.com", model: "deepseek-chat" };
}

export function saveDeepSeekConfig(cfg: DeepSeekConfig): void {
  try {
    localStorage.setItem(DS_STORAGE_KEY, JSON.stringify(cfg));
  } catch {
    // ignore
  }
}

async function jsonRequest<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(apiUrl(url), init);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.error || `Request failed (${res.status})`);
  }
  return data as T;
}

export function fetchHealth(): Promise<HealthResponse> {
  return jsonRequest<HealthResponse>("/api/health");
}

export function fetchCatalog(): Promise<CatalogResponse> {
  return jsonRequest<CatalogResponse>("/api/catalog");
}

export function parseUploadedFile(
  file: File,
  options?: { sheet_name?: string; deepseek?: DeepSeekConfig; useDeepSeek?: boolean }
): Promise<ParsedTable> {
  const headers: Record<string, string> = {
    "Content-Type": "application/octet-stream",
    "X-Filename": encodeURIComponent(file.name),
  };
  if (options?.sheet_name) {
    headers["X-Sheet-Name"] = encodeURIComponent(options.sheet_name);
  }
  if (options?.useDeepSeek === false) {
    headers["X-Use-DeepSeek"] = "0";
  }
  if (options?.deepseek?.apiKey) {
    headers["X-DeepSeek-Key"] = encodeURIComponent(options.deepseek.apiKey);
  }
  if (options?.deepseek?.baseUrl) {
    headers["X-DeepSeek-Base-Url"] = encodeURIComponent(options.deepseek.baseUrl);
  }
  if (options?.deepseek?.model) {
    headers["X-DeepSeek-Model"] = encodeURIComponent(options.deepseek.model);
  }
  return jsonRequest<ParsedTable>(apiUrl("/api/upload"), {
    method: "POST",
    headers,
    body: file,
  });
}

export function inspectTableColumns(
  tableId: string,
  options: {
    sheet_name?: string;
    header_row?: number;
    sequence_col?: string;
    id_col?: string;
    extraction_mode?: "direct" | "strip_modifications";
  }
): Promise<ParsedTable> {
  return jsonRequest<ParsedTable>(`/api/tables/${encodeURIComponent(tableId)}/inspect`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(options),
  });
}

export function runDeepSeekDetect(
  tableId: string,
  cfg?: DeepSeekConfig
): Promise<ParsedTable> {
  return jsonRequest<ParsedTable>(`/api/tables/${encodeURIComponent(tableId)}/ai-detect`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      api_key: cfg?.apiKey || "",
      base_url: cfg?.baseUrl || "",
      model: cfg?.model || "",
    }),
  });
}

export function parsePastedText(text: string): Promise<ParsedTable> {
  return jsonRequest<ParsedTable>("/api/parse-file", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ filename: "pasted.txt", text }),
  });
}

export function startRankingJob(payload: {
  table_id: string;
  modules: string[];
  sequence_col: string;
  id_col: string;
  extraction_mode?: "direct" | "strip_modifications";
}): Promise<{ job_id: string }> {
  return jsonRequest<{ job_id: string }>("/api/jobs", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function fetchJob(
  jobId: string,
  params?: {
    sort_by?: string;
    sort_order?: string;
    applicable_only?: boolean;
    exclude_cp?: boolean;
    improved_only?: boolean;
    edit_kind?: string;
    search?: string;
    page?: number;
    page_size?: number;
  }
): Promise<JobResponse> {
  const qs = new URLSearchParams();
  if (params?.sort_by) qs.set("sort_by", params.sort_by);
  if (params?.sort_order) qs.set("sort_order", params.sort_order);
  if (params?.applicable_only) qs.set("applicable_only", "1");
  if (params?.exclude_cp) qs.set("exclude_cp", "1");
  if (params?.improved_only) qs.set("improved_only", "1");
  if (params?.edit_kind) qs.set("edit_kind", params.edit_kind);
  if (params?.search) qs.set("search", params.search);
  if (params?.page) qs.set("page", String(params.page));
  if (params?.page_size) qs.set("page_size", String(params.page_size));
  const query = qs.toString();
  return jsonRequest<JobResponse>(`/api/jobs/${encodeURIComponent(jobId)}${query ? `?${query}` : ""}`);
}

export function exportUrl(
  jobId: string,
  format: "xlsx" | "csv",
  params: {
    sort_by?: string;
    sort_order?: string;
    applicable_only?: boolean;
    exclude_cp?: boolean;
    improved_only?: boolean;
    edit_kind?: string;
    search?: string;
    lang?: Lang;
  }
): string {
  const qs = new URLSearchParams();
  if (params.sort_by) qs.set("sort_by", params.sort_by);
  if (params.sort_order) qs.set("sort_order", params.sort_order);
  if (params.applicable_only) qs.set("applicable_only", "1");
  if (params.exclude_cp) qs.set("exclude_cp", "1");
  if (params.improved_only) qs.set("improved_only", "1");
  if (params.edit_kind) qs.set("edit_kind", params.edit_kind);
  if (params.search) qs.set("search", params.search);
  if (params.lang) qs.set("lang", params.lang);
  return apiUrl(`/api/jobs/${encodeURIComponent(jobId)}/export.${format}?${qs.toString()}`);
}

export function analyzeSingleSequence(payload: {
  sequence: string;
  modules: string[];
}): Promise<{
  row: RankedRow;
  endpoint_columns: EndpointColumn[];
  selected_modules: string[];
}> {
  return jsonRequest("/api/analyze-one", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function previewOptimize(payload: {
  sequence: string;
  modules: string[];
}): Promise<OptimizePreviewResponse> {
  return jsonRequest<OptimizePreviewResponse>("/api/optimize/preview", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function startOptimizeJob(payload: {
  sequence: string;
  modes: OptimizeMode[];
  modules: string[];
}): Promise<{ job_id: string; variant_count: number }> {
  return jsonRequest<{ job_id: string; variant_count: number }>("/api/optimize", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function cancelJob(jobId: string): Promise<{ status: string }> {
  return jsonRequest<{ status: string }>(`/api/jobs/${encodeURIComponent(jobId)}/cancel`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({}),
  });
}
