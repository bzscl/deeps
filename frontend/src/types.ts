// 前端与后端共享的核心数据结构集中放在这里，避免组件各自声明不一致的类型。
export type ConnectionState = "connecting" | "connected" | "reconnecting" | "closed";
export type RunMode = "research" | "investment_report";

/** 当前登录用户；后端已经过滤了密码哈希等敏感字段。 */
export interface User {
  id: string;
  username: string;
  email: string;
  created_at: string;
}

/** 左侧历史列表使用的轻量对话信息，不包含具体消息。 */
export interface ConversationSummary {
  id: string;
  user_id: string;
  title: string;
  status: string;
  created_at: string;
  updated_at: string;
  last_message_at: string | null;
  run_count: number;
  is_running?: number | boolean;
}

/** Agent 执行过程中通过 WebSocket 推送并持久化的事件类型。 */
export type MonitorEventName =
  | "session_created"
  | "tool_start"
  | "tool_result"
  | "tool_error"
  | "model_request"
  | "model_retry"
  | "model_response"
  | "model_error"
  | "assistant_call"
  | "task_result"
  | "task_cancelled"
  | "error"
  | string;

export interface MonitorMessage {
  id?: number;
  type: "monitor_event";
  event: MonitorEventName;
  message: string;
  data: Record<string, unknown>;
  timestamp: string;
  run_id?: string;
}

/** WebSocket 心跳响应，与业务事件组成联合类型便于安全分支判断。 */
export interface PongMessage {
  type: "pong";
  message: string;
}

export type SocketMessage = MonitorMessage | PongMessage;

/** 从 PostgreSQL 恢复的一轮“用户问题 + 助手回答 + 执行事件”。 */
export interface PersistedTurn {
  id: string;
  content: string;
  result: string;
  status: string;
  is_running: boolean;
  timestamp: string;
  events: MonitorMessage[];
}

/** 上传附件或 Agent 生成文件的统一前端表示。 */
export interface OutputFile {
  name: string;
  type: "file" | string;
  kind: "upload" | "output";
  path: string;
  run_id?: string;
  size: number;
  mtime: number;
}

/** 打开一个历史对话时，后端一次返回完整轮次和文件列表。 */
export interface ConversationDetailResponse {
  conversation: ConversationSummary;
  turns: PersistedTurn[];
  files: OutputFile[];
}

/** 启动后台 Agent 后立即返回的运行标识。 */
export interface TaskResponse {
  status: "started" | string;
  conversation_id: string;
  thread_id: string;
  run_id: string;
}

export interface CancelTaskResponse {
  status: "cancelled" | "cancelling" | string;
  conversation_id: string;
  run_id: string;
  message?: string;
}

export interface UploadResponse {
  status: "uploaded" | string;
  files: string[];
}

export interface FileListResponse {
  files: OutputFile[];
}

/** Ant Design 上传列表转换后的本地文件对象。 */
export interface UploadedItem {
  uid: string;
  name: string;
  size: number;
  raw: File;
}

export interface UploadedFileLabel {
  uid: string;
  name: string;
}

/** 自建知识库元数据。 */
export interface KnowledgeBase {
  id: string;
  owner_user_id: string;
  name: string;
  description: string;
  embedding_model: string;
  embedding_dimension: number;
  status: "active" | "deleted" | string;
  created_at: string;
  updated_at: string;
}

export type KnowledgeDocumentStatus =
  | "uploaded"
  | "parsing"
  | "chunking"
  | "embedding"
  | "indexing"
  | "ready"
  | "failed"
  | "deleted"
  | string;

/** PostgreSQL 中保存的知识库文档记录。 */
export interface KnowledgeDocument {
  id: string;
  knowledge_base_id: string;
  filename: string;
  storage_path: string;
  file_hash: string;
  mime_type: string | null;
  file_size: number;
  status: KnowledgeDocumentStatus;
  chunk_count: number;
  token_count: number;
  error_message: string | null;
  metadata_json: Record<string, unknown>;
  created_at: string;
  updated_at: string;
}

export interface IngestionJob {
  id: string;
  document_id: string;
  status: "queued" | "running" | "completed" | "failed" | "cancelled" | "interrupted" | string;
  progress: number;
  current_stage: string;
  retry_count: number;
  error_message: string | null;
  created_at: string;
  updated_at: string;
  started_at: string | null;
  finished_at: string | null;
}

export interface KnowledgeUploadResponse {
  document: KnowledgeDocument;
  job: IngestionJob;
}

/** 子块命中、排名分数及用于生成的父块上下文。 */
export interface KnowledgeSearchResult {
  chunk_id: string;
  knowledge_base_id: string;
  document_id: string;
  filename: string;
  mime_type: string | null;
  chunk_index: number;
  content: string;
  content_hash: string;
  page_start: number | null;
  page_end: number | null;
  heading_path: string[];
  source_block_indices: number[];
  estimated_tokens: number;
  document_metadata: Record<string, unknown>;
  score: number | null;
  bm25_score?: number | null;
  fusion_score?: number | null;
  parent_id?: string | null;
  parent_content?: string | null;
  citation: string;
}

export interface KnowledgeSearchResponse {
  query: string;
  results: KnowledgeSearchResult[];
  context?: string;
}
