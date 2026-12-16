import { API_BASE_URL } from "./config";
import type {
  CancelTaskResponse,
  ConversationDetailResponse,
  ConversationSummary,
  FileListResponse,
  IngestionJob,
  KnowledgeBase,
  KnowledgeDocument,
  KnowledgeSearchResponse,
  KnowledgeUploadResponse,
  RunMode,
  TaskResponse,
  UploadResponse,
  User
} from "../types";

function apiUrl(path: string): string {
  // API 地址统一从 config.ts 获取，部署时只需修改环境变量。
  return `${API_BASE_URL}${path}`;
}

/** 保留 HTTP 状态码，页面可以区分未登录、校验失败和服务端异常。 */
export class ApiError extends Error {
  status: number;

  constructor(message: string, status: number) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

async function requestJson<T>(input: RequestInfo | URL, init?: RequestInit): Promise<T> {
  // credentials: include 让跨端口开发环境也携带 HttpOnly 登录 Cookie。
  const response = await fetch(input, {
    ...init,
    credentials: "include"
  });
  if (response.status === 204) {
    // DELETE/退出登录等接口没有响应体，避免继续解析空 JSON。
    return undefined as T;
  }
  const contentType = response.headers.get("content-type") || "";
  const payload = contentType.includes("application/json")
    ? await response.json()
    : await response.text();

  if (!response.ok) {
    // FastAPI 错误通常位于 detail 字段；非 JSON 响应则回退到文本或状态码。
    const detail =
      typeof payload === "object" && payload && "detail" in payload
        ? payload.detail
        : undefined;
    const message =
      typeof detail === "string"
        ? detail
        : detail && typeof detail === "object" && "message" in detail
          ? String(detail.message)
          : detail !== undefined
            ? JSON.stringify(detail)
        : typeof payload === "string" && payload
          ? payload
          : `HTTP ${response.status}`;
    throw new ApiError(message, response.status);
  }
  return payload as T;
}

function jsonRequest(method: string, body?: unknown): RequestInit {
  /** 统一构造 JSON 请求，避免每个接口重复声明 Header 和序列化逻辑。 */
  return {
    method,
    headers: { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body)
  };
}

export async function registerUser(
  username: string,
  email: string,
  password: string
): Promise<{ user: User }> {
  // 注册成功后端会直接签发登录 Cookie，并返回安全的用户公开字段。
  return requestJson(apiUrl("/api/auth/register"), jsonRequest("POST", { username, email, password }));
}

export async function loginUser(login: string, password: string): Promise<{ user: User }> {
  return requestJson(apiUrl("/api/auth/login"), jsonRequest("POST", { login, password }));
}

export async function logoutUser(): Promise<void> {
  return requestJson(apiUrl("/api/auth/logout"), { method: "POST" });
}

export async function getCurrentUser(): Promise<{ user: User }> {
  // 页面刷新时用服务端 Cookie 恢复登录状态。
  return requestJson(apiUrl("/api/auth/me"));
}

export async function listConversations(): Promise<{ conversations: ConversationSummary[] }> {
  return requestJson(apiUrl("/api/conversations"));
}

export async function createConversation(title = "新对话"): Promise<{ conversation: ConversationSummary }> {
  return requestJson(apiUrl("/api/conversations"), jsonRequest("POST", { title }));
}

export async function getConversation(conversationId: string): Promise<ConversationDetailResponse> {
  // 返回完整持久化轮次、事件和文件，而不是只依赖浏览器内存。
  return requestJson(apiUrl(`/api/conversations/${encodeURIComponent(conversationId)}`));
}

export async function renameConversation(
  conversationId: string,
  title: string
): Promise<{ conversation: ConversationSummary }> {
  return requestJson(
    apiUrl(`/api/conversations/${encodeURIComponent(conversationId)}`),
    jsonRequest("PATCH", { title })
  );
}

export async function deleteConversation(conversationId: string): Promise<void> {
  return requestJson(apiUrl(`/api/conversations/${encodeURIComponent(conversationId)}`), {
    method: "DELETE"
  });
}

export async function startTask(query: string, conversationId: string, mode: RunMode): Promise<TaskResponse> {
  // 后端先保存用户问题，再异步启动 Agent，因此这里很快返回 run_id。
  return requestJson(
    apiUrl(`/api/conversations/${encodeURIComponent(conversationId)}/runs`),
    jsonRequest("POST", { query, mode })
  );
}

export async function cancelTask(
  conversationId: string,
  runId: string
): Promise<CancelTaskResponse> {
  return requestJson(
    apiUrl(
      `/api/conversations/${encodeURIComponent(conversationId)}/runs/${encodeURIComponent(runId)}/cancel`
    ),
    { method: "POST" }
  );
}

export async function uploadConversationFiles(
  files: File[],
  conversationId: string
): Promise<UploadResponse> {
  // 不手动设置 Content-Type，让浏览器为 FormData 自动生成 multipart boundary。
  const formData = new FormData();
  files.forEach((file) => formData.append("files", file));
  return requestJson(
    apiUrl(`/api/conversations/${encodeURIComponent(conversationId)}/files`),
    { method: "POST", body: formData }
  );
}

export async function listConversationFiles(conversationId: string): Promise<FileListResponse> {
  return requestJson(apiUrl(`/api/conversations/${encodeURIComponent(conversationId)}/files`));
}

export function getDownloadUrl(
  conversationId: string,
  path: string,
  kind: "upload" | "output" = "output"
): string {
  // URLSearchParams 负责正确编码文件路径，避免手工拼接查询参数。
  const url = new URL(
    apiUrl(`/api/conversations/${encodeURIComponent(conversationId)}/files/download`)
  );
  url.searchParams.set("path", path);
  url.searchParams.set("kind", kind);
  return url.toString();
}

// 自建知识库 ---------------------------------------------------------------
export async function listKnowledgeBases(): Promise<{ knowledge_bases: KnowledgeBase[] }> {
  return requestJson(apiUrl("/api/knowledge-bases"));
}

export async function createKnowledgeBase(
  name: string,
  description: string
): Promise<{ knowledge_base: KnowledgeBase }> {
  return requestJson(
    apiUrl("/api/knowledge-bases"),
    jsonRequest("POST", { name, description })
  );
}

export async function updateKnowledgeBase(
  knowledgeBaseId: string,
  values: { name?: string; description?: string }
): Promise<{ knowledge_base: KnowledgeBase }> {
  return requestJson(
    apiUrl(`/api/knowledge-bases/${encodeURIComponent(knowledgeBaseId)}`),
    jsonRequest("PATCH", values)
  );
}

export async function deleteKnowledgeBase(knowledgeBaseId: string): Promise<void> {
  return requestJson(
    apiUrl(`/api/knowledge-bases/${encodeURIComponent(knowledgeBaseId)}`),
    { method: "DELETE" }
  );
}

export async function listKnowledgeDocuments(
  knowledgeBaseId: string
): Promise<{ documents: KnowledgeDocument[] }> {
  return requestJson(
    apiUrl(`/api/knowledge-bases/${encodeURIComponent(knowledgeBaseId)}/documents`)
  );
}

export async function uploadKnowledgeDocument(
  knowledgeBaseId: string,
  file: File,
  parser: "native" | "mineru" = "native"
): Promise<KnowledgeUploadResponse> {
  const formData = new FormData();
  formData.append("file", file);
  return requestJson(
    apiUrl(`/api/knowledge-bases/${encodeURIComponent(knowledgeBaseId)}/documents?parser=${parser}`),
    { method: "POST", body: formData }
  );
}

export async function retryKnowledgeDocument(
  knowledgeBaseId: string,
  documentId: string,
  parser: "native" | "mineru" = "native"
): Promise<KnowledgeUploadResponse> {
  return requestJson(
    apiUrl(
      `/api/knowledge-bases/${encodeURIComponent(knowledgeBaseId)}/documents/${encodeURIComponent(documentId)}/ingest?parser=${parser}`
    ),
    { method: "POST" }
  );
}

export async function deleteKnowledgeDocument(
  knowledgeBaseId: string,
  documentId: string
): Promise<void> {
  return requestJson(
    apiUrl(
      `/api/knowledge-bases/${encodeURIComponent(knowledgeBaseId)}/documents/${encodeURIComponent(documentId)}`
    ),
    { method: "DELETE" }
  );
}

export async function getIngestionJob(jobId: string): Promise<{ job: IngestionJob }> {
  return requestJson(apiUrl(`/api/knowledge-ingestion-jobs/${encodeURIComponent(jobId)}`));
}

export async function searchKnowledgeBase(
  knowledgeBaseId: string,
  values: {
    query: string;
    limit: number;
    min_score: number | null;
    include_context: boolean;
  }
): Promise<KnowledgeSearchResponse> {
  return requestJson(
    apiUrl(`/api/knowledge-bases/${encodeURIComponent(knowledgeBaseId)}/search`),
    jsonRequest("POST", values)
  );
}
