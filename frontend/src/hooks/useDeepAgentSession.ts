import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { ChatTurn } from "../components/ConversationThread";
import {
  cancelTask,
  getConversation,
  listConversationFiles,
  startTask,
  uploadConversationFiles
} from "../lib/api";
import { WS_BASE_URL } from "../lib/config";
import type {
  ConnectionState,
  MonitorMessage,
  OutputFile,
  RunMode,
  SocketMessage,
  UploadedFileLabel,
  UploadedItem
} from "../types";

function extractString(data: Record<string, unknown>, key: string): string | null {
  // WebSocket payload 是 unknown 字典，使用前先做运行时类型收窄。
  const value = data[key];
  return typeof value === "string" ? value : null;
}

function attachOutputFiles(turns: ChatTurn[], files: OutputFile[]): ChatTurn[] {
  const outputFiles = files.filter((file) => file.kind === "output");
  return turns.map((turn, index) => ({
    ...turn,
    // 投研报告按运行归档，早期未关联运行的产物沿用最新一轮的显示位置。
    files: outputFiles.filter((file) =>
      file.run_id ? file.run_id === turn.id : index === turns.length - 1
    )
  }));
}

export function useDeepAgentSession(
  conversationId: string | null,
  onConversationChanged?: () => void
) {
  // socket 和定时器放在 ref 中，更新它们不应触发组件重新渲染。
  const socketRef = useRef<WebSocket | null>(null);
  const reconnectTimerRef = useRef<number | undefined>(undefined);
  const heartbeatTimerRef = useRef<number | undefined>(undefined);
  // 两个 Set 分别用于避免重复上传文件，以及避免重复接收同一 Run 的事件。
  const uploadedNameSetRef = useRef<Set<string>>(new Set());
  const turnIdsRef = useRef<Set<string>>(new Set());
  const [connectionState, setConnectionState] = useState<ConnectionState>("closed");
  const [turns, setTurns] = useState<ChatTurn[]>([]);
  const [files, setFiles] = useState<OutputFile[]>([]);
  const [lastError, setLastError] = useState("");
  const [lastPongAt, setLastPongAt] = useState("");
  const [isRunning, setIsRunning] = useState(false);
  const [isCancelling, setIsCancelling] = useState(false);
  const [isUploading, setIsUploading] = useState(false);
  const [currentRunId, setCurrentRunId] = useState<string | null>(null);
  const [uploadedItems, setUploadedItems] = useState<UploadedFileLabel[]>([]);

  const clearSocketTimers = useCallback(() => {
    // 切换对话、重连或卸载时统一清除心跳和重连定时器。
    if (reconnectTimerRef.current) {
      window.clearTimeout(reconnectTimerRef.current);
      reconnectTimerRef.current = undefined;
    }
    if (heartbeatTimerRef.current) {
      window.clearInterval(heartbeatTimerRef.current);
      heartbeatTimerRef.current = undefined;
    }
  }, []);

  const loadConversation = useCallback(async () => {
    // 以服务端 PostgreSQL 为真实数据源，刷新或重新登录后都能恢复完整对话。
    if (!conversationId) {
      setTurns([]);
      setFiles([]);
      setIsRunning(false);
      setCurrentRunId(null);
      return;
    }
    const detail = await getConversation(conversationId);
    // API 的持久化 Turn 转换成 ConversationThread 使用的展示模型。
    const mappedTurns: ChatTurn[] = detail.turns.map((turn) => ({
      id: turn.id,
      content: turn.content,
      events: turn.events,
      files: [],
      isRunning: turn.is_running,
      result: turn.result,
      timestamp: turn.timestamp
    }));
    setTurns(attachOutputFiles(mappedTurns, detail.files));
    setFiles(detail.files);
    // 页面刷新时可能已有后台任务运行，通过数据库状态恢复取消按钮和 run_id。
    const runningTurn = detail.turns.find((turn) => turn.is_running);
    setIsRunning(Boolean(runningTurn));
    setCurrentRunId(runningTurn?.id || null);
    const uploads = detail.files
      .filter((file) => file.kind === "upload")
      .map((file) => ({ uid: `${file.path}-${file.mtime}`, name: file.name }));
    uploadedNameSetRef.current = new Set(uploads.map((item) => item.name));
    setUploadedItems(uploads);
  }, [conversationId]);

  useEffect(() => {
    // WebSocket 事件到达时用此 Set 判断当前页面是否已包含对应 Run。
    turnIdsRef.current = new Set(turns.map((turn) => turn.id));
  }, [turns]);

  useEffect(() => {
    // conversationId 改变时先清理旧对话的瞬时状态，再加载新对话。
    setTurns([]);
    setFiles([]);
    setLastError("");
    setIsRunning(false);
    setCurrentRunId(null);
    setUploadedItems([]);
    uploadedNameSetRef.current.clear();
    if (conversationId) {
      loadConversation().catch((error: unknown) => {
        setLastError(error instanceof Error ? error.message : "加载历史会话失败");
      });
    }
  }, [conversationId, loadConversation]);

  const refreshFiles = useCallback(async () => {
    // Agent 可能在运行中持续生成文件，因此文件列表可以独立于消息刷新。
    if (!conversationId) {
      return;
    }
    const response = await listConversationFiles(conversationId);
    setFiles(response.files || []);
    setTurns((previous) => attachOutputFiles(previous, response.files || []));
    const uploads = (response.files || [])
      .filter((file) => file.kind === "upload")
      .map((file) => ({ uid: `${file.path}-${file.mtime}`, name: file.name }));
    uploadedNameSetRef.current = new Set(uploads.map((item) => item.name));
    setUploadedItems(uploads);
  }, [conversationId]);

  useEffect(() => {
    // 每个对话使用独立 WebSocket 地址，事件只会更新当前 conversationId。
    if (!conversationId) {
      setConnectionState("closed");
      return;
    }
    let disposed = false;

    function connect() {
      // 建立新连接前主动关闭旧连接，防止切换对话后继续接收旧事件。
      clearSocketTimers();
      const hadSocket = Boolean(socketRef.current);
      socketRef.current?.close();
      setConnectionState(hadSocket ? "reconnecting" : "connecting");
      const socket = new WebSocket(
        `${WS_BASE_URL}/ws/conversations/${encodeURIComponent(conversationId!)}`
      );
      socketRef.current = socket;

      socket.onopen = () => {
        if (disposed) return;
        setConnectionState("connected");
        setLastError("");
        // 定时心跳用于及时发现代理、网络或后端断连。
        heartbeatTimerRef.current = window.setInterval(() => {
          if (socket.readyState === WebSocket.OPEN) socket.send("ping");
        }, 25000);
      };

      socket.onmessage = (event) => {
        // 闭包中的旧 socket 即使晚到消息，也不能再修改当前对话状态。
        if (socketRef.current !== socket) return;
        try {
          const payload = JSON.parse(event.data) as SocketMessage;
          if (payload.type === "pong") {
            setLastPongAt(new Date().toISOString());
            return;
          }
          const runId = payload.run_id;
          if (!runId) return;
          setTurns((previous) =>
            previous.map((turn) => {
              if (turn.id !== runId) return turn;
              // 持久化事件带自增 id，重连后重复收到时不会重复展示。
              const alreadyPresent = payload.id
                ? turn.events.some((item) => item.id === payload.id)
                : false;
              const events = alreadyPresent ? turn.events : [...turn.events, payload];
              if (payload.event === "task_result") {
                // 最终事件同时结束运行态并写入当前轮的展示结果。
                return {
                  ...turn,
                  events,
                  isRunning: false,
                  result: extractString(payload.data, "result") || payload.message
                };
              }
              if (payload.event === "task_cancelled" || payload.event === "error") {
                return { ...turn, events, isRunning: false, result: turn.result || payload.message };
              }
              return { ...turn, events };
            })
          );
          if (!turnIdsRef.current.has(runId)) {
            // HTTP 创建 Run 与 WebSocket 事件可能先后到达，缺少轮次时回源重载。
            void loadConversation();
          }
          if (payload.event === "task_result" || payload.event === "task_cancelled" || payload.event === "error") {
            // 三种终态统一清理运行状态，并延迟刷新生成文件和左侧列表。
            setIsRunning(false);
            setIsCancelling(false);
            setCurrentRunId(null);
            if (payload.event === "error") setLastError(payload.message);
            window.setTimeout(() => {
              void refreshFiles();
              onConversationChanged?.();
            }, 150);
          }
        } catch (error) {
          setLastError(error instanceof Error ? error.message : "WebSocket 消息解析失败");
        }
      };

      socket.onerror = () => {
        if (!disposed && socketRef.current === socket) {
          setLastError("WebSocket 连接异常，请确认后端服务已启动");
        }
      };
      socket.onclose = (event) => {
        if (socketRef.current !== socket) return;
        clearSocketTimers();
        if (disposed) {
          setConnectionState("closed");
          return;
        }
        if (event.code === 4401 || event.code === 4403 || event.code === 4404) {
          // 鉴权、Origin 或所有权失败不能自动重连，否则会形成无效重试循环。
          setConnectionState("closed");
          setLastError("会话连接无权限或登录已过期");
          return;
        }
        setConnectionState("reconnecting");
        // 普通网络断开两秒后自动恢复连接。
        reconnectTimerRef.current = window.setTimeout(connect, 2000);
      };
    }

    connect();
    return () => {
      // effect 清理函数确保组件卸载或切换对话时不会遗留后台连接。
      disposed = true;
      clearSocketTimers();
      socketRef.current?.close();
      socketRef.current = null;
    };
  }, [clearSocketTimers, conversationId, loadConversation, onConversationChanged, refreshFiles]);

  useEffect(() => {
    // WebSocket 推送业务事件，但文件生成过程可能没有逐文件事件，运行中定时补拉文件。
    if (!conversationId || !isRunning) return;
    const timer = window.setInterval(() => {
      refreshFiles().catch(() => undefined);
    }, 3000);
    return () => window.clearInterval(timer);
  }, [conversationId, isRunning, refreshFiles]);

  const submitTask = useCallback(
    async (query: string, targetConversationId = conversationId, mode: RunMode = "research") => {
      if (!targetConversationId) throw new Error("请先创建会话");
      const cleanQuery = query.trim();
      if (!cleanQuery) throw new Error("请输入研搜任务");
      setIsRunning(true);
      setIsCancelling(false);
      setLastError("");
      try {
        // 后端先持久化用户消息并返回 run_id，随后由 WebSocket 接收执行进度。
        const response = await startTask(cleanQuery, targetConversationId, mode);
        setCurrentRunId(response.run_id);
        if (targetConversationId === conversationId) {
          await loadConversation();
        }
        onConversationChanged?.();
        return response;
      } catch (error) {
        setIsRunning(false);
        throw error;
      }
    },
    [conversationId, loadConversation, onConversationChanged]
  );

  const cancelCurrentTask = useCallback(async () => {
    if (!conversationId || !currentRunId || !isRunning) {
      throw new Error("当前没有正在执行的任务");
    }
    setIsCancelling(true);
    try {
      // 只有服务端确认 cancelled 后才立即重载；cancelling 状态等待后续终态事件。
      const response = await cancelTask(conversationId, currentRunId);
      if (response.status === "cancelled") {
        await loadConversation();
        setIsRunning(false);
        setCurrentRunId(null);
      }
      return response;
    } finally {
      setIsCancelling(false);
    }
  }, [conversationId, currentRunId, isRunning, loadConversation]);

  const uploadFiles = useCallback(
    async (items: UploadedItem[], targetConversationId = conversationId) => {
      if (!targetConversationId) throw new Error("请先创建会话");
      // 同一对话中按文件名过滤已经上传的附件，避免用户重复点击上传。
      const nextItems = items.filter((item) => !uploadedNameSetRef.current.has(item.name));
      if (nextItems.length === 0) {
        return { status: "uploaded", files: Array.from(uploadedNameSetRef.current) };
      }
      setIsUploading(true);
      try {
        const response = await uploadConversationFiles(
          nextItems.map((item) => item.raw),
          targetConversationId
        );
        if (targetConversationId === conversationId) {
          await refreshFiles();
        }
        return response;
      } finally {
        setIsUploading(false);
      }
    },
    [conversationId, refreshFiles]
  );

  // 侧边栏统计来自当前对话的全部持久化事件。
  const allEvents = useMemo(() => turns.flatMap((turn) => turn.events), [turns]);
  const stats = useMemo(
    () => ({
      toolEvents: allEvents.filter((event) => event.event === "tool_start").length,
      assistantEvents: allEvents.filter((event) => event.event === "assistant_call").length,
      errorEvents: allEvents.filter((event) => event.event === "error").length,
      fileCount: files.length
    }),
    [allEvents, files.length]
  );

  return {
    connectionState,
    files,
    isCancelling,
    isRunning,
    isUploading,
    lastError,
    lastPongAt,
    refreshFiles,
    stats,
    cancelCurrentTask,
    submitTask,
    turns,
    uploadFiles,
    uploadedItems
  };
}
