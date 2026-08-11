// 开发环境默认连接本地 FastAPI；部署时通过 VITE_API_BASE_URL 覆盖。
const DEFAULT_API_BASE_URL = "http://localhost:8000";

function stripTrailingSlash(value: string): string {
  // 统一去掉末尾斜杠，避免拼接接口路径时出现双斜杠。
  return value.replace(/\/+$/, "");
}

function deriveWsBaseUrl(apiBaseUrl: string): string {
  // 未单独配置 WebSocket 地址时，根据 HTTP/HTTPS 自动推导 ws/wss。
  if (import.meta.env.VITE_WS_BASE_URL) {
    return stripTrailingSlash(import.meta.env.VITE_WS_BASE_URL);
  }

  if (apiBaseUrl.startsWith("https://")) {
    return apiBaseUrl.replace(/^https:\/\//, "wss://");
  }

  if (apiBaseUrl.startsWith("http://")) {
    return apiBaseUrl.replace(/^http:\/\//, "ws://");
  }

  return `${window.location.protocol === "https:" ? "wss" : "ws"}://${window.location.host}`;
}

export const API_BASE_URL = stripTrailingSlash(
  import.meta.env.VITE_API_BASE_URL || DEFAULT_API_BASE_URL
);

// WebSocket 与 API 使用同一后端来源，Cookie 会在握手时完成鉴权。
export const WS_BASE_URL = deriveWsBaseUrl(API_BASE_URL);
