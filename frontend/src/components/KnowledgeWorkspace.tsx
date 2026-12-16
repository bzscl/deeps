import {
  BookOutlined,
  CloudUploadOutlined,
  DatabaseOutlined,
  DeleteOutlined,
  EditOutlined,
  FileSearchOutlined,
  FileTextOutlined,
  PlusOutlined,
  ReloadOutlined,
  SearchOutlined,
  SyncOutlined,
} from "@ant-design/icons";
import {
  Alert,
  App as AntApp,
  Button,
  Empty,
  Form,
  Input,
  InputNumber,
  Modal,
  Popconfirm,
  Progress,
  Segmented,
  Spin,
  Tag,
  Tooltip,
  Upload,
} from "antd";
import type { UploadFile } from "antd";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  createKnowledgeBase,
  deleteKnowledgeBase,
  deleteKnowledgeDocument,
  getIngestionJob,
  listKnowledgeBases,
  listKnowledgeDocuments,
  retryKnowledgeDocument,
  searchKnowledgeBase,
  updateKnowledgeBase,
  uploadKnowledgeDocument,
} from "../lib/api";
import type {
  IngestionJob,
  KnowledgeBase,
  KnowledgeDocument,
  KnowledgeDocumentStatus,
  KnowledgeSearchResponse,
} from "../types";

interface KnowledgeBaseFormValues {
  name: string;
  description?: string;
}

const ACTIVE_DOCUMENT_STATUSES = new Set([
  "uploaded",
  "parsing",
  "chunking",
  "embedding",
  "indexing",
]);
const TERMINAL_JOB_STATUSES = new Set([
  "completed",
  "failed",
  "cancelled",
  "interrupted",
]);

const DOCUMENT_STATUS_LABELS: Record<string, string> = {
  uploaded: "等待入库",
  parsing: "解析中",
  chunking: "切分中",
  embedding: "向量化中",
  indexing: "写入索引",
  ready: "可检索",
  failed: "入库失败",
  deleted: "已删除",
};

const STAGE_LABELS: Record<string, string> = {
  queued: "等待执行",
  validation: "校验文件",
  parsing: "解析文档",
  chunking: "文本切分",
  embedding: "生成向量",
  indexing: "写入 Milvus",
  completed: "入库完成",
};

function formatBytes(value: number): string {
  if (!Number.isFinite(value) || value <= 0) return "0 B";
  const units = ["B", "KB", "MB", "GB"];
  const index = Math.min(Math.floor(Math.log(value) / Math.log(1024)), units.length - 1);
  return `${(value / 1024 ** index).toFixed(index === 0 ? 0 : 1)} ${units[index]}`;
}

function formatDate(value: string): string {
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return "--";
  return date.toLocaleString("zh-CN", {
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
    hour12: false,
  });
}

function documentStatusColor(status: KnowledgeDocumentStatus): string {
  if (status === "ready") return "success";
  if (status === "failed") return "error";
  if (ACTIVE_DOCUMENT_STATUSES.has(status)) return "processing";
  return "default";
}

function latestJobForDocument(
  jobs: Record<string, IngestionJob>,
  documentId: string,
): IngestionJob | undefined {
  return Object.values(jobs)
    .filter((job) => job.document_id === documentId)
    .sort((left, right) => left.created_at.localeCompare(right.created_at))
    .at(-1);
}

export function KnowledgeWorkspace() {
  const { message } = AntApp.useApp();
  const [knowledgeBases, setKnowledgeBases] = useState<KnowledgeBase[]>([]);
  const [selectedKnowledgeBaseId, setSelectedKnowledgeBaseId] = useState<string | null>(null);
  const selectedIdRef = useRef<string | null>(null);
  const [documents, setDocuments] = useState<KnowledgeDocument[]>([]);
  const [jobs, setJobs] = useState<Record<string, IngestionJob>>({});
  const [baseLoading, setBaseLoading] = useState(true);
  const [documentLoading, setDocumentLoading] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [parser, setParser] = useState<"native" | "mineru">("native");
  const [deletingBaseId, setDeletingBaseId] = useState<string | null>(null);
  const [deletingDocumentId, setDeletingDocumentId] = useState<string | null>(null);
  const [retryingDocumentId, setRetryingDocumentId] = useState<string | null>(null);
  const [fileList, setFileList] = useState<UploadFile[]>([]);
  const [createModalOpen, setCreateModalOpen] = useState(false);
  const [editModalOpen, setEditModalOpen] = useState(false);
  const [savingBase, setSavingBase] = useState(false);
  const [createForm] = Form.useForm<KnowledgeBaseFormValues>();
  const [editForm] = Form.useForm<KnowledgeBaseFormValues>();
  const [searchQuery, setSearchQuery] = useState("");
  const [searchLimit, setSearchLimit] = useState(8);
  const [minScore, setMinScore] = useState<number | null>(0.6);
  const [searching, setSearching] = useState(false);
  const [searchResponse, setSearchResponse] = useState<KnowledgeSearchResponse | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);

  const selectedKnowledgeBase = useMemo(
    () => knowledgeBases.find((item) => item.id === selectedKnowledgeBaseId) || null,
    [knowledgeBases, selectedKnowledgeBaseId],
  );

  const refreshKnowledgeBases = useCallback(async (preferredId?: string) => {
    setBaseLoading(true);
    try {
      const response = await listKnowledgeBases();
      setKnowledgeBases(response.knowledge_bases);
      setSelectedKnowledgeBaseId((current) => {
        const target = preferredId || current;
        if (target && response.knowledge_bases.some((item) => item.id === target)) {
          return target;
        }
        return response.knowledge_bases[0]?.id || null;
      });
      setLoadError(null);
    } catch (error) {
      setLoadError(error instanceof Error ? error.message : "知识库列表加载失败");
    } finally {
      setBaseLoading(false);
    }
  }, []);

  const refreshDocuments = useCallback(async (knowledgeBaseId: string, showSpinner = false) => {
    if (showSpinner) setDocumentLoading(true);
    try {
      const response = await listKnowledgeDocuments(knowledgeBaseId);
      if (selectedIdRef.current === knowledgeBaseId) {
        setDocuments(response.documents);
      }
    } catch (error) {
      if (selectedIdRef.current === knowledgeBaseId) {
        message.error(error instanceof Error ? error.message : "文档列表加载失败");
      }
    } finally {
      if (showSpinner && selectedIdRef.current === knowledgeBaseId) {
        setDocumentLoading(false);
      }
    }
  }, [message]);

  useEffect(() => {
    void refreshKnowledgeBases();
  }, [refreshKnowledgeBases]);

  useEffect(() => {
    selectedIdRef.current = selectedKnowledgeBaseId;
    setDocuments([]);
    setJobs({});
    setSearchResponse(null);
    setFileList([]);
    if (selectedKnowledgeBaseId) {
      void refreshDocuments(selectedKnowledgeBaseId, true);
    }
  }, [refreshDocuments, selectedKnowledgeBaseId]);

  // 页面刷新后旧任务的 job_id 不在浏览器内存里，轮询文档列表仍能同步最终状态。
  useEffect(() => {
    if (!selectedKnowledgeBaseId || !documents.some((item) => ACTIVE_DOCUMENT_STATUSES.has(item.status))) {
      return;
    }
    const timer = window.setInterval(() => {
      void refreshDocuments(selectedKnowledgeBaseId);
    }, 2500);
    return () => window.clearInterval(timer);
  }, [documents, refreshDocuments, selectedKnowledgeBaseId]);

  // 新上传和重试任务保留 job_id，可展示后端报告的精确阶段与百分比。
  useEffect(() => {
    const activeJobs = Object.values(jobs).filter((job) => !TERMINAL_JOB_STATUSES.has(job.status));
    if (activeJobs.length === 0 || !selectedKnowledgeBaseId) return;

    let polling = false;
    const pollJobs = async () => {
      if (polling) return;
      polling = true;
      try {
        const responses = await Promise.all(
          activeJobs.map((job) => getIngestionJob(job.id).catch(() => null)),
        );
        let reachedTerminalState = false;
        setJobs((current) => {
          const next = { ...current };
          responses.forEach((response) => {
            if (!response) return;
            next[response.job.id] = response.job;
            if (TERMINAL_JOB_STATUSES.has(response.job.status)) reachedTerminalState = true;
          });
          return next;
        });
        if (reachedTerminalState) {
          await refreshDocuments(selectedKnowledgeBaseId);
        }
      } finally {
        polling = false;
      }
    };

    const timer = window.setInterval(() => void pollJobs(), 1500);
    return () => window.clearInterval(timer);
  }, [jobs, refreshDocuments, selectedKnowledgeBaseId]);

  async function handleCreateKnowledgeBase() {
    try {
      const values = await createForm.validateFields();
      setSavingBase(true);
      const response = await createKnowledgeBase(values.name.trim(), values.description?.trim() || "");
      await refreshKnowledgeBases(response.knowledge_base.id);
      createForm.resetFields();
      setCreateModalOpen(false);
      message.success("知识库已创建");
    } catch (error) {
      if (error instanceof Error) message.error(error.message);
    } finally {
      setSavingBase(false);
    }
  }

  function openEditModal() {
    if (!selectedKnowledgeBase) return;
    editForm.setFieldsValue({
      name: selectedKnowledgeBase.name,
      description: selectedKnowledgeBase.description,
    });
    setEditModalOpen(true);
  }

  async function handleUpdateKnowledgeBase() {
    if (!selectedKnowledgeBase) return;
    try {
      const values = await editForm.validateFields();
      setSavingBase(true);
      await updateKnowledgeBase(selectedKnowledgeBase.id, {
        name: values.name.trim(),
        description: values.description?.trim() || "",
      });
      await refreshKnowledgeBases(selectedKnowledgeBase.id);
      setEditModalOpen(false);
      message.success("知识库信息已更新");
    } catch (error) {
      if (error instanceof Error) message.error(error.message);
    } finally {
      setSavingBase(false);
    }
  }

  async function handleDeleteKnowledgeBase(knowledgeBaseId: string) {
    setDeletingBaseId(knowledgeBaseId);
    try {
      await deleteKnowledgeBase(knowledgeBaseId);
      message.success("知识库及其向量数据已删除");
      await refreshKnowledgeBases();
    } catch (error) {
      message.error(error instanceof Error ? error.message : "删除知识库失败");
    } finally {
      setDeletingBaseId(null);
    }
  }

  async function handleUpload() {
    if (!selectedKnowledgeBaseId) {
      message.warning("请先创建并选择一个知识库");
      return;
    }
    const file = fileList[0]?.originFileObj;
    if (!file) {
      message.warning("请先选择文档");
      return;
    }
    setUploading(true);
    try {
      const response = await uploadKnowledgeDocument(selectedKnowledgeBaseId, file, parser);
      setDocuments((current) => [response.document, ...current]);
      setJobs((current) => ({ ...current, [response.job.id]: response.job }));
      setFileList([]);
      message.success("文件已上传，后台正在构建知识库索引");
    } catch (error) {
      message.error(error instanceof Error ? error.message : "上传失败");
    } finally {
      setUploading(false);
    }
  }

  async function handleRetry(document: KnowledgeDocument) {
    if (!selectedKnowledgeBaseId) return;
    setRetryingDocumentId(document.id);
    try {
      const response = await retryKnowledgeDocument(selectedKnowledgeBaseId, document.id, parser);
      setDocuments((current) => current.map((item) => item.id === document.id ? response.document : item));
      setJobs((current) => ({ ...current, [response.job.id]: response.job }));
      message.success(document.status === "ready" ? "已提交索引重建任务" : "已重新提交入库任务");
    } catch (error) {
      message.error(error instanceof Error ? error.message : "重试失败");
    } finally {
      setRetryingDocumentId(null);
    }
  }

  async function handleDeleteDocument(documentId: string) {
    if (!selectedKnowledgeBaseId) return;
    setDeletingDocumentId(documentId);
    try {
      await deleteKnowledgeDocument(selectedKnowledgeBaseId, documentId);
      setDocuments((current) => current.filter((item) => item.id !== documentId));
      setJobs((current) => Object.fromEntries(
        Object.entries(current).filter(([, job]) => job.document_id !== documentId),
      ));
      message.success("文档及其向量已删除");
    } catch (error) {
      message.error(error instanceof Error ? error.message : "删除文档失败");
    } finally {
      setDeletingDocumentId(null);
    }
  }

  async function handleSearch() {
    const query = searchQuery.trim();
    if (!selectedKnowledgeBaseId || !query) {
      message.warning("请输入检索问题");
      return;
    }
    setSearching(true);
    try {
      const response = await searchKnowledgeBase(selectedKnowledgeBaseId, {
        query,
        limit: searchLimit,
        min_score: minScore,
        include_context: true,
      });
      setSearchResponse(response);
    } catch (error) {
      message.error(error instanceof Error ? error.message : "检索失败");
    } finally {
      setSearching(false);
    }
  }

  const readyDocuments = documents.filter((item) => item.status === "ready");
  const totalChunks = readyDocuments.reduce((sum, item) => sum + item.chunk_count, 0);

  return (
    <main className="knowledge-main">
      <header className="knowledge-topbar">
        <div>
          <span className="panel-kicker">KNOWLEDGE WORKSPACE</span>
          <h2>私有知识库</h2>
          <p>上传文档、跟踪入库进度，并查看向量与关键词混合检索的命中文档。</p>
        </div>
        <Button icon={<ReloadOutlined />} onClick={() => void refreshKnowledgeBases()} loading={baseLoading}>
          刷新
        </Button>
      </header>

      {loadError ? <Alert message={loadError} showIcon type="error" closable /> : null}

      <section className="knowledge-workspace">
        <aside className="knowledge-sidebar-panel knowledge-panel">
          <div className="knowledge-panel-heading">
            <div>
              <span className="panel-kicker">COLLECTIONS</span>
              <h3>知识库列表</h3>
            </div>
            <Tooltip title="创建知识库">
              <Button
                aria-label="创建知识库"
                icon={<PlusOutlined />}
                onClick={() => setCreateModalOpen(true)}
                shape="circle"
                type="primary"
              />
            </Tooltip>
          </div>

          <div className="knowledge-base-list">
            {baseLoading && knowledgeBases.length === 0 ? <Spin /> : null}
            {!baseLoading && knowledgeBases.length === 0 ? (
              <Empty description="还没有知识库" image={Empty.PRESENTED_IMAGE_SIMPLE} />
            ) : null}
            {knowledgeBases.map((knowledgeBase) => (
              <div
                className={`knowledge-base-item ${selectedKnowledgeBaseId === knowledgeBase.id ? "knowledge-base-item--active" : ""}`}
                key={knowledgeBase.id}
              >
                <button onClick={() => setSelectedKnowledgeBaseId(knowledgeBase.id)} type="button">
                  <BookOutlined aria-hidden />
                  <span>
                    <strong>{knowledgeBase.name}</strong>
                    <small>{knowledgeBase.description || "暂无描述"}</small>
                  </span>
                </button>
                <Popconfirm
                  title="删除这个知识库？"
                  description="源文件、数据库记录和 Milvus 向量都会被删除。"
                  okText="删除"
                  okButtonProps={{ danger: true, loading: deletingBaseId === knowledgeBase.id }}
                  onConfirm={() => void handleDeleteKnowledgeBase(knowledgeBase.id)}
                >
                  <Button aria-label={`删除 ${knowledgeBase.name}`} danger icon={<DeleteOutlined />} size="small" type="text" />
                </Popconfirm>
              </div>
            ))}
          </div>

          <Button block icon={<PlusOutlined />} onClick={() => setCreateModalOpen(true)}>
            新建知识库
          </Button>
        </aside>

        <div className="knowledge-detail">
          {!selectedKnowledgeBase ? (
            <div className="knowledge-panel knowledge-empty">
              <DatabaseOutlined />
              <h3>创建第一个私有知识库</h3>
              <p>知识库创建后即可上传 PDF、Word、Markdown 或纯文本文件。</p>
              <Button icon={<PlusOutlined />} onClick={() => setCreateModalOpen(true)} type="primary">
                创建知识库
              </Button>
            </div>
          ) : (
            <>
              <section className="knowledge-panel knowledge-overview">
                <div className="knowledge-panel-heading">
                  <div>
                    <span className="panel-kicker">ACTIVE COLLECTION</span>
                    <h3>{selectedKnowledgeBase.name}</h3>
                    <p>{selectedKnowledgeBase.description || "尚未填写知识库描述"}</p>
                  </div>
                  <Button icon={<EditOutlined />} onClick={openEditModal}>编辑</Button>
                </div>
                <div className="knowledge-metrics">
                  <div><span>文档</span><strong>{documents.length}</strong></div>
                  <div><span>可检索</span><strong>{readyDocuments.length}</strong></div>
                  <div><span>文本块</span><strong>{totalChunks}</strong></div>
                  <div><span>向量维度</span><strong>{selectedKnowledgeBase.embedding_dimension}</strong></div>
                </div>
                <div className="knowledge-model-line">
                  <DatabaseOutlined />
                  <span>Embedding 模型</span>
                  <code>{selectedKnowledgeBase.embedding_model}</code>
                </div>
              </section>

              <section className="knowledge-panel">
                <div className="knowledge-panel-heading">
                  <div>
                    <span className="panel-kicker">INGESTION</span>
                    <h3>上传并构建检索索引</h3>
                  </div>
                  <CloudUploadOutlined className="knowledge-heading-icon" />
                </div>
                <div className="knowledge-parser-choice">
                  <Segmented<"native" | "mineru">
                    aria-label="文档解析方式"
                    value={parser}
                    onChange={setParser}
                    disabled={uploading}
                    options={[
                      { label: "默认解析", value: "native" },
                      { label: "MinerU", value: "mineru" },
                    ]}
                  />
                  <span>用于 PDF 和 DOCX 的上传、重试及索引重建。Markdown 和 TXT 始终使用默认解析。</span>
                </div>
                <Upload.Dragger
                  accept=".pdf,.docx,.md,.markdown,.txt"
                  beforeUpload={() => false}
                  fileList={fileList}
                  maxCount={1}
                  multiple={false}
                  onChange={({ fileList: next }) => setFileList(next.slice(-1))}
                  onRemove={() => {
                    setFileList([]);
                    return true;
                  }}
                >
                  <p className="ant-upload-drag-icon"><CloudUploadOutlined /></p>
                  <p className="ant-upload-text">点击或拖拽一个文档到这里</p>
                  <p className="ant-upload-hint">支持 PDF、DOCX、Markdown、TXT；文件会保存到本地并在后台完成解析、切分和向量化。</p>
                </Upload.Dragger>
                <div className="knowledge-upload-actions">
                  <span>{fileList[0] ? `待上传：${fileList[0].name}` : "一次上传一个文件"}</span>
                  <Button
                    disabled={fileList.length === 0}
                    icon={<CloudUploadOutlined />}
                    loading={uploading}
                    onClick={() => void handleUpload()}
                    type="primary"
                  >
                    上传并入库
                  </Button>
                </div>
              </section>

              <section className="knowledge-panel">
                <div className="knowledge-panel-heading">
                  <div>
                    <span className="panel-kicker">DOCUMENTS</span>
                    <h3>文档与入库状态</h3>
                  </div>
                  <Button
                    icon={<ReloadOutlined />}
                    loading={documentLoading}
                    onClick={() => void refreshDocuments(selectedKnowledgeBase.id, true)}
                    size="small"
                  >
                    刷新
                  </Button>
                </div>
                <div className="knowledge-document-list">
                  {documentLoading && documents.length === 0 ? <Spin /> : null}
                  {!documentLoading && documents.length === 0 ? (
                    <Empty description="还没有上传文档" image={Empty.PRESENTED_IMAGE_SIMPLE} />
                  ) : null}
                  {documents.map((document) => {
                    const job = latestJobForDocument(jobs, document.id);
                    const progress = job?.progress ?? (document.status === "ready" ? 100 : 0);
                    const active = ACTIVE_DOCUMENT_STATUSES.has(document.status) ||
                      job?.status === "queued" || job?.status === "running";
                    return (
                      <article className="knowledge-document-card" key={document.id}>
                        <div className="knowledge-document-icon"><FileTextOutlined /></div>
                        <div className="knowledge-document-body">
                          <div className="knowledge-document-title">
                            <strong>{document.filename}</strong>
                            <Tag color={documentStatusColor(document.status)}>
                              {DOCUMENT_STATUS_LABELS[document.status] || document.status}
                            </Tag>
                          </div>
                          <div className="knowledge-document-meta">
                            <span>{formatBytes(document.file_size)}</span>
                            {document.metadata_json?.parser === "mineru" && <span>MinerU</span>}
                            <span>{document.chunk_count} 块</span>
                            <span>{document.token_count} tokens</span>
                            <span>{formatDate(document.created_at)}</span>
                          </div>
                          {job && (active || job.status === "failed") ? (
                            <div className="knowledge-job-progress">
                              <Progress
                                percent={progress}
                                size="small"
                                status={job.status === "failed" ? "exception" : job.status === "completed" ? "success" : "active"}
                              />
                              <small>{STAGE_LABELS[job.current_stage] || job.current_stage}</small>
                            </div>
                          ) : active ? (
                            <div className="knowledge-document-waiting"><SyncOutlined spin /> 后台处理中，正在刷新状态…</div>
                          ) : null}
                          {document.error_message || job?.error_message ? (
                            <Alert
                              message={document.error_message || job?.error_message}
                              showIcon
                              type="error"
                            />
                          ) : null}
                        </div>
                        <div className="knowledge-document-actions">
                          {!active && (document.status === "failed" || document.status === "uploaded" ||
                            document.status === "ready") ? (
                            <Tooltip title={document.status === "ready" ? "重建检索索引" : "重新执行入库流水线"}>
                              <Button
                                aria-label={`重新入库 ${document.filename}`}
                                icon={<ReloadOutlined />}
                                loading={retryingDocumentId === document.id}
                                onClick={() => void handleRetry(document)}
                                size="small"
                              />
                            </Tooltip>
                          ) : null}
                          <Popconfirm
                            title="删除这个文档？"
                            description="源文件、切分记录和 Milvus 向量都会被删除。"
                            okText="删除"
                            okButtonProps={{ danger: true, loading: deletingDocumentId === document.id }}
                            onConfirm={() => void handleDeleteDocument(document.id)}
                          >
                            <Button aria-label={`删除 ${document.filename}`} danger icon={<DeleteOutlined />} size="small" />
                          </Popconfirm>
                        </div>
                      </article>
                    );
                  })}
                </div>
              </section>

              <section className="knowledge-panel knowledge-search-panel">
                <div className="knowledge-panel-heading">
                  <div>
                    <span className="panel-kicker">RETRIEVAL TEST</span>
                    <h3>测试混合检索</h3>
                  </div>
                  <FileSearchOutlined className="knowledge-heading-icon" />
                </div>
                <div className="knowledge-search-form">
                  <Input.TextArea
                    autoSize={{ minRows: 2, maxRows: 5 }}
                    onChange={(event) => setSearchQuery(event.target.value)}
                    onPressEnter={(event) => {
                      if (!event.shiftKey) {
                        event.preventDefault();
                        void handleSearch();
                      }
                    }}
                    placeholder="例如：企业面临哪些供应链风险？"
                    value={searchQuery}
                  />
                  <label>
                    <span>返回数量</span>
                    <InputNumber min={1} max={100} onChange={(value) => setSearchLimit(value || 8)} value={searchLimit} />
                  </label>
                  <label>
                    <span>向量相似度下限</span>
                    <InputNumber
                      min={-1}
                      max={1}
                      step={0.05}
                      onChange={(value) => setMinScore(value)}
                      placeholder="不过滤"
                      value={minScore}
                    />
                  </label>
                  <Button
                    disabled={readyDocuments.length === 0}
                    icon={<SearchOutlined />}
                    loading={searching}
                    onClick={() => void handleSearch()}
                    type="primary"
                  >
                    开始检索
                  </Button>
                </div>
                {readyDocuments.length === 0 ? (
                  <Alert message="至少需要一个状态为“可检索”的文档才能测试检索。" showIcon type="info" />
                ) : null}

                {searchResponse ? (
                  <div className="knowledge-search-results">
                    <div className="knowledge-results-heading">
                      <strong>命中 {searchResponse.results.length} 个文本块</strong>
                      <span>问题：{searchResponse.query}</span>
                    </div>
                    {searchResponse.results.length === 0 ? (
                      <Empty description="没有检索到相关片段" image={Empty.PRESENTED_IMAGE_SIMPLE} />
                    ) : null}
                    {searchResponse.results.map((result, index) => (
                      <article className="knowledge-result-card" key={result.chunk_id}>
                        <div className="knowledge-result-source">
                          <span>#{index + 1}</span>
                          <strong>{result.citation || result.filename}</strong>
                          {typeof result.fusion_score === "number" ? (
                            <Tag color="cyan">RRF {result.fusion_score.toFixed(4)}</Tag>
                          ) : typeof result.score === "number" ? (
                            <Tag color="cyan">余弦 {result.score.toFixed(4)}</Tag>
                          ) : null}
                        </div>
                        {result.heading_path.length ? (
                          <small className="knowledge-heading-path">{result.heading_path.join(" / ")}</small>
                        ) : null}
                        <p>{result.content}</p>
                        {result.parent_content && result.parent_content !== result.content ? (
                          <details className="knowledge-context-preview">
                            <summary>查看父块上下文</summary>
                            <pre>{result.parent_content}</pre>
                          </details>
                        ) : null}
                      </article>
                    ))}
                    {searchResponse.context ? (
                      <details className="knowledge-context-preview">
                        <summary>查看将发送给大模型的拼接上下文</summary>
                        <pre>{searchResponse.context}</pre>
                      </details>
                    ) : null}
                  </div>
                ) : null}
              </section>
            </>
          )}
        </div>
      </section>

      <Modal
        okText="创建"
        cancelText="取消"
        confirmLoading={savingBase}
        onCancel={() => {
          setCreateModalOpen(false);
          createForm.resetFields();
        }}
        onOk={() => void handleCreateKnowledgeBase()}
        open={createModalOpen}
        title="创建知识库"
      >
        <Form form={createForm} layout="vertical" requiredMark={false}>
          <Form.Item label="知识库名称" name="name" rules={[{ required: true, message: "请输入知识库名称" }, { max: 120 }]}>
            <Input maxLength={120} placeholder="例如：公司内部资料" />
          </Form.Item>
          <Form.Item label="描述" name="description" rules={[{ max: 5000 }]}>
            <Input.TextArea maxLength={5000} placeholder="说明这个知识库保存哪些资料" rows={4} showCount />
          </Form.Item>
        </Form>
      </Modal>

      <Modal
        okText="保存"
        cancelText="取消"
        confirmLoading={savingBase}
        onCancel={() => setEditModalOpen(false)}
        onOk={() => void handleUpdateKnowledgeBase()}
        open={editModalOpen}
        title="编辑知识库"
      >
        <Form form={editForm} layout="vertical" requiredMark={false}>
          <Form.Item label="知识库名称" name="name" rules={[{ required: true, message: "请输入知识库名称" }, { max: 120 }]}>
            <Input maxLength={120} />
          </Form.Item>
          <Form.Item label="描述" name="description" rules={[{ max: 5000 }]}>
            <Input.TextArea maxLength={5000} rows={4} showCount />
          </Form.Item>
        </Form>
      </Modal>
    </main>
  );
}
