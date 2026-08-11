import {
  DownloadOutlined,
  FileMarkdownOutlined,
  FilePdfOutlined,
  FileTextOutlined,
  ReloadOutlined
} from "@ant-design/icons";
import { Button, Empty, Tooltip } from "antd";
import { getDownloadUrl } from "../lib/api";
import type { OutputFile } from "../types";

function formatBytes(value: number): string {
  // 文件大小来自后端字节数，按最合适的单位展示。
  if (value < 1024) {
    return `${value} B`;
  }
  if (value < 1024 * 1024) {
    return `${(value / 1024).toFixed(1)} KB`;
  }
  return `${(value / 1024 / 1024).toFixed(1)} MB`;
}

function formatMtime(value: number): string {
  // 后端 mtime 是 Unix 秒，JavaScript Date 需要毫秒。
  const date = new Date(value * 1000);
  if (Number.isNaN(date.getTime())) {
    return "未知时间";
  }
  return date.toLocaleString("zh-CN", {
    hour12: false,
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit"
  });
}

function FileIcon({ name }: { name: string }) {
  // 只根据扩展名选择图标，不根据扩展名判断文件安全性。
  if (name.endsWith(".pdf")) {
    return <FilePdfOutlined aria-hidden />;
  }
  if (name.endsWith(".md")) {
    return <FileMarkdownOutlined aria-hidden />;
  }
  return <FileTextOutlined aria-hidden />;
}

interface FileDockProps {
  // 下载接口必须带 conversationId，后端据此再次校验用户所有权。
  conversationId: string;
  files: OutputFile[];
  onRefresh: () => void;
  sessionPath: string;
}

export function FileDock({ conversationId, files, onRefresh, sessionPath }: FileDockProps) {
  // sessionPath 仅用于展示安全的相对工作区信息，不应暴露服务器绝对路径。
  return (
    <section className="console-panel file-panel" aria-labelledby="file-title">
      <div className="panel-heading">
        <div>
          <span className="panel-kicker">ARTIFACTS</span>
          <h2 id="file-title">输出文件</h2>
        </div>
        <Tooltip title="刷新文件列表">
          <Button
            aria-label="刷新文件列表"
            className="icon-button"
            icon={<ReloadOutlined />}
            onClick={onRefresh}
            shape="circle"
          />
        </Tooltip>
      </div>

      {sessionPath ? <p className="path-readout">{sessionPath}</p> : null}

      {files.length === 0 ? (
        <div className="compact-empty">
          <Empty description="暂无输出产物" image={Empty.PRESENTED_IMAGE_SIMPLE} />
        </div>
      ) : (
        <ul className="file-list">
          {files.map((file) => (
            <li className="file-item" key={`${file.kind}-${file.path}`}>
              <div className="file-icon">
                <FileIcon name={file.name} />
              </div>
              <div className="file-copy">
                <strong title={file.name}>{file.name}</strong>
                <span>
                  {formatBytes(file.size)} · {formatMtime(file.mtime)}
                </span>
              </div>
              <Tooltip title="下载">
                <Button
                  aria-label={`下载 ${file.name}`}
                  className="icon-button"
                  href={getDownloadUrl(conversationId, file.path, file.kind)}
                  icon={<DownloadOutlined />}
                  shape="circle"
                />
              </Tooltip>
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}
