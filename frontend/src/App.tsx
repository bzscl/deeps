import {
  ApiOutlined,
  BookOutlined,
  BranchesOutlined,
  CheckCircleOutlined,
  CloseCircleOutlined,
  DeleteOutlined,
  LogoutOutlined,
  MessageOutlined,
  PlusOutlined,
  ToolOutlined,
  UserOutlined
} from "@ant-design/icons";
import { Alert, App as AntApp, Button, Popconfirm, Spin, Tooltip } from "antd";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { AuthScreen } from "./components/AuthScreen";
import { ChatComposer } from "./components/ChatComposer";
import { ConversationThread } from "./components/ConversationThread";
import { KnowledgeWorkspace } from "./components/KnowledgeWorkspace";
import { useDeepAgentSession } from "./hooks/useDeepAgentSession";
import {
  ApiError,
  createConversation,
  deleteConversation,
  getCurrentUser,
  listConversations,
  logoutUser
} from "./lib/api";
import type { ConnectionState, ConversationSummary, RunMode, UploadedItem, User } from "./types";

type WorkspaceView = "chat" | "knowledge";

function connectionLabel(state: ConnectionState): string {
  // 将内部连接状态转换成侧边栏可读文本。
  const labels: Record<ConnectionState, string> = {
    connecting: "连接中",
    connected: "已连接",
    reconnecting: "重连中",
    closed: "未连接"
  };
  return labels[state];
}

function formatConversationTime(value: string | null): string {
  // 历史列表只展示到分钟，完整时间仍保存在后端。
  if (!value) return "刚刚";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return "";
  return date.toLocaleString("zh-CN", {
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
    hour12: false
  });
}

export default function App() {
  const { message } = AntApp.useApp();
  // 登录用户和对话列表属于页面级状态；具体消息与 WebSocket 状态交给自定义 Hook 管理。
  const [authLoading, setAuthLoading] = useState(true);
  const [user, setUser] = useState<User | null>(null);
  const [conversations, setConversations] = useState<ConversationSummary[]>([]);
  const [selectedConversationId, setSelectedConversationId] = useState<string | null>(null);
  const [query, setQuery] = useState("");
  const [runMode, setRunMode] = useState<RunMode>("research");
  const [stagedItems, setStagedItems] = useState<UploadedItem[]>([]);
  const [conversationLoading, setConversationLoading] = useState(false);
  const [workspaceView, setWorkspaceView] = useState<WorkspaceView>("chat");
  const streamRef = useRef<HTMLElement | null>(null);

  const refreshConversations = useCallback(async () => {
    if (!user) return;
    const response = await listConversations();
    setConversations(response.conversations);
    // 刷新列表后尽量保留当前选择；若对话已删除则自动选中最新一条。
    setSelectedConversationId((current) => {
      if (current && response.conversations.some((item) => item.id === current)) {
        return current;
      }
      return response.conversations[0]?.id || null;
    });
  }, [user]);

  // conversationId 变化时 Hook 会断开旧 WebSocket、加载新对话并连接新通道。
  const session = useDeepAgentSession(selectedConversationId, refreshConversations);

  useEffect(() => {
    // 首次加载不相信浏览器本地状态，而是通过 HttpOnly Cookie 向后端确认用户身份。
    getCurrentUser()
      .then((response) => setUser(response.user))
      .catch((error: unknown) => {
        if (!(error instanceof ApiError) || error.status !== 401) {
          message.error(error instanceof Error ? error.message : "读取登录状态失败");
        }
      })
      .finally(() => setAuthLoading(false));
  }, [message]);

  useEffect(() => {
    // 登录成功或退出登录时同步刷新/清空用户自己的历史对话。
    if (!user) {
      setConversations([]);
      setSelectedConversationId(null);
      return;
    }
    setConversationLoading(true);
    refreshConversations()
      .catch((error: unknown) => {
        message.error(error instanceof Error ? error.message : "加载历史会话失败");
      })
      .finally(() => setConversationLoading(false));
  }, [message, refreshConversations, user]);

  useEffect(() => {
    // 新事件或回复出现后，将对话区域平滑滚动到底部。
    const streamNode = streamRef.current;
    if (!streamNode) return;
    window.requestAnimationFrame(() => {
      streamNode.scrollTo({ top: streamNode.scrollHeight, behavior: "smooth" });
    });
  }, [session.turns]);

  const currentConversation = useMemo(
    () => conversations.find((item) => item.id === selectedConversationId) || null,
    [conversations, selectedConversationId]
  );

  async function handleNewConversation() {
    // 新建只切换 conversationId，不会清除或覆盖旧对话的数据库记录。
    try {
      const response = await createConversation();
      setConversations((previous) => [response.conversation, ...previous]);
      setSelectedConversationId(response.conversation.id);
      setWorkspaceView("chat");
      setQuery("");
      setRunMode("research");
      setStagedItems([]);
    } catch (error) {
      message.error(error instanceof Error ? error.message : "新建会话失败");
    }
  }

  async function handleDeleteConversation(conversationId: string) {
    // 后端会再次校验所有权；删除成功后重新拉取列表以选择有效对话。
    try {
      await deleteConversation(conversationId);
      message.success("会话已删除");
      await refreshConversations();
    } catch (error) {
      message.error(error instanceof Error ? error.message : "删除会话失败");
    }
  }

  async function ensureConversation(): Promise<string> {
    // 允许用户在尚未手动新建对话时直接提问或上传，按需创建持久化对话。
    if (selectedConversationId) return selectedConversationId;
    const response = await createConversation();
    setConversations((previous) => [response.conversation, ...previous]);
    setSelectedConversationId(response.conversation.id);
    return response.conversation.id;
  }

  async function handleSubmit() {
    const cleanQuery = query.trim();
    if (!cleanQuery) {
      message.warning("请输入研搜任务");
      return;
    }
    try {
      const targetConversationId = await ensureConversation();
      // 清空输入框后由 Hook 提交；失败时 catch 会恢复用户原问题。
      setQuery("");
      await session.submitTask(cleanQuery, targetConversationId, runMode);
      message.success("任务已启动，执行过程会持久保存");
    } catch (error) {
      setQuery(cleanQuery);
      message.error(error instanceof Error ? error.message : "任务启动失败");
    }
  }

  async function handleCancel() {
    try {
      const response = await session.cancelCurrentTask();
      message.info(response.status === "cancelling" ? "正在等待当前调用结束" : "任务已取消");
    } catch (error) {
      message.error(error instanceof Error ? error.message : "取消任务失败");
    }
  }

  async function handleUpload(items: UploadedItem[]) {
    try {
      const targetConversationId = await ensureConversation();
      const response = await session.uploadFiles(items, targetConversationId);
      setStagedItems([]);
      message.success(`已上传 ${response.files.length} 个文件`);
    } catch (error) {
      message.error(error instanceof Error ? error.message : "上传失败");
    }
  }

  async function handleLogout() {
    try {
      await logoutUser();
    } finally {
      // 即使网络异常也清理前端敏感状态，服务端 Cookie 会在可用时被撤销。
      setUser(null);
      setConversations([]);
      setSelectedConversationId(null);
      setWorkspaceView("chat");
      setRunMode("research");
    }
  }

  if (authLoading) {
    // 身份恢复完成前不展示登录页，避免已登录用户看到界面闪烁。
    return (
      <div className="app-loading">
        <Spin size="large" />
        <span>正在恢复登录状态...</span>
      </div>
    );
  }

  if (!user) {
    // AuthScreen 成功后只需回传 User，本组件会自动触发历史列表加载。
    return <AuthScreen onAuthenticated={setUser} />;
  }

  const online = session.connectionState === "connected";

  return (
    <div className="chat-app-shell min-h-dvh">
      <aside className="chat-sidebar" aria-label="历史会话">
        <div className="sidebar-brand">
          <h1>DeepDiligence</h1>
          <p>智能投研尽调与对话平台</p>
        </div>

        <nav className="sidebar-primary-nav" aria-label="工作区导航">
          <button
            className={`sidebar-nav-button ${workspaceView === "chat" ? "sidebar-nav-button--active" : ""}`}
            onClick={() => setWorkspaceView("chat")}
            type="button"
          >
            <MessageOutlined aria-hidden />
            <span>研搜对话</span>
          </button>
          <button
            className={`sidebar-nav-button ${workspaceView === "knowledge" ? "sidebar-nav-button--active" : ""}`}
            onClick={() => setWorkspaceView("knowledge")}
            type="button"
          >
            <BookOutlined aria-hidden />
            <span>知识库</span>
          </button>
        </nav>

        <Button
          block
          className="new-chat-button"
          icon={<PlusOutlined />}
          onClick={() => void handleNewConversation()}
        >
          新建研搜
        </Button>

        {workspaceView === "chat" ? (
          <>
            <div className="conversation-history-heading">
              <span className="sidebar-label">历史对话</span>
              <strong>{conversations.length}</strong>
            </div>
            <div className="conversation-history-list">
              {conversationLoading ? <Spin size="small" /> : null}
              {!conversationLoading && conversations.length === 0 ? (
                <div className="conversation-history-empty">点击上方按钮创建第一条对话</div>
              ) : null}
              {conversations.map((conversation) => (
                <button
                  className={`conversation-history-item ${
                    selectedConversationId === conversation.id ? "conversation-history-item--active" : ""
                  }`}
                  key={conversation.id}
                  onClick={() => {
                    setSelectedConversationId(conversation.id);
                    setWorkspaceView("chat");
                  }}
                  type="button"
                >
                  <MessageOutlined aria-hidden />
                  <span>
                    <strong>{conversation.title}</strong>
                    <small>
                      {formatConversationTime(conversation.last_message_at || conversation.updated_at)} · {conversation.run_count} 轮
                    </small>
                  </span>
                  <Popconfirm
                    description="删除后将不再显示这条会话"
                    onConfirm={(event) => {
                      event?.stopPropagation();
                      void handleDeleteConversation(conversation.id);
                    }}
                    onCancel={(event) => event?.stopPropagation()}
                    title="删除会话？"
                  >
                    <Tooltip title="删除会话">
                      <DeleteOutlined
                        className="conversation-delete"
                        onClick={(event) => event.stopPropagation()}
                      />
                    </Tooltip>
                  </Popconfirm>
                </button>
              ))}
            </div>
          </>
        ) : (
          <div className="sidebar-knowledge-tip">
            <BookOutlined aria-hidden />
            <span>
              <strong>本地 RAG</strong>
              <small>文档、向量和检索服务均由当前项目管理。</small>
            </span>
          </div>
        )}

        {workspaceView === "chat" ? <div className="sidebar-status-list sidebar-status-list--compact">
          <div className={`sidebar-status ${online ? "sidebar-status--online" : "sidebar-status--warn"}`}>
            <ApiOutlined aria-hidden />
            <span>实时连接</span>
            <strong>{connectionLabel(session.connectionState)}</strong>
          </div>
          <div className="sidebar-status">
            <BranchesOutlined aria-hidden />
            <span>助手调度</span>
            <strong>{session.stats.assistantEvents}</strong>
          </div>
          <div className="sidebar-status">
            <ToolOutlined aria-hidden />
            <span>工具调用</span>
            <strong>{session.stats.toolEvents}</strong>
          </div>
          <div className={session.stats.errorEvents ? "sidebar-status sidebar-status--error" : "sidebar-status"}>
            <CloseCircleOutlined aria-hidden />
            <span>异常</span>
            <strong>{session.stats.errorEvents}</strong>
          </div>
        </div> : null}

        <div className="sidebar-account">
          <UserOutlined aria-hidden />
          <span>
            <strong>{user.username}</strong>
            <small>{user.email}</small>
          </span>
          <Tooltip title="退出登录">
            <Button
              aria-label="退出登录"
              icon={<LogoutOutlined />}
              onClick={() => void handleLogout()}
              shape="circle"
              type="text"
            />
          </Tooltip>
        </div>
      </aside>

      <nav className="mobile-workspace-nav" aria-label="移动端工作区导航">
        <button
          className={workspaceView === "chat" ? "mobile-workspace-nav--active" : ""}
          onClick={() => setWorkspaceView("chat")}
          type="button"
        >
          <MessageOutlined /> 研搜对话
        </button>
        <button
          className={workspaceView === "knowledge" ? "mobile-workspace-nav--active" : ""}
          onClick={() => setWorkspaceView("knowledge")}
          type="button"
        >
          <BookOutlined /> 知识库
        </button>
      </nav>

      {workspaceView === "knowledge" ? <KnowledgeWorkspace /> : <main className="chat-main">
        <header className="chat-topbar">
          <div>
            <span className="panel-kicker">DeepDiligence</span>
            <h2>{currentConversation?.title || "新建一条研搜对话"}</h2>
          </div>
          <div className={`run-indicator ${session.isRunning ? "run-indicator--live" : ""}`}>
            {session.isRunning ? <BranchesOutlined aria-hidden /> : <CheckCircleOutlined aria-hidden />}
            {session.isRunning ? "研搜中" : "已保存"}
          </div>
        </header>

        {session.lastError ? (
          <Alert className="chat-alert" message={session.lastError} showIcon type="error" />
        ) : null}

        <section className="chat-stream-panel" ref={streamRef}>
          <ConversationThread
            conversationId={selectedConversationId || ""}
            onUseExample={(prompt, mode = "research") => {
              setQuery(prompt);
              setRunMode(mode);
            }}
            turns={session.turns}
          />
        </section>

        <ChatComposer
          isCancelling={session.isCancelling}
          isRunning={session.isRunning}
          isUploading={session.isUploading}
          mode={runMode}
          onCancel={() => void handleCancel()}
          onModeChange={setRunMode}
          onNewSession={() => void handleNewConversation()}
          onQueryChange={setQuery}
          onStagedItemsChange={setStagedItems}
          onSubmit={() => void handleSubmit()}
          onUpload={handleUpload}
          query={query}
          stagedItems={stagedItems}
          uploadedItems={session.uploadedItems}
        />
      </main>}
    </div>
  );
}
