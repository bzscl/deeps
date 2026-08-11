// 前端与后端共享的核心数据结构集中放在这里，避免组件各自声明不一致的类型。
export type ConnectionState = "connecting" | "connected" | "reconnecting" | "closed";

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
