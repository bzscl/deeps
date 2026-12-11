import { LockOutlined, MailOutlined, UserOutlined } from "@ant-design/icons";
import { Button, Input, Segmented } from "antd";
import { useState } from "react";
import { loginUser, registerUser } from "../lib/api";
import type { User } from "../types";

interface AuthScreenProps {
  // 登录或注册成功后，把用户对象交给 App 统一切换到工作台。
  onAuthenticated: (user: User) => void;
}

export function AuthScreen({ onAuthenticated }: AuthScreenProps) {
  // 登录和注册复用同一张卡片；切换模式时只改变需要展示的字段。
  const [mode, setMode] = useState<"login" | "register">("login");
  const [login, setLogin] = useState("");
  const [username, setUsername] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState("");
  const [submitting, setSubmitting] = useState(false);

  async function handleSubmit() {
    // submitting 防止用户连续点击造成重复注册或重复创建 Session。
    setSubmitting(true);
    setError("");
    try {
      const response =
        mode === "login"
          ? await loginUser(login, password)
          : await registerUser(username, email, password);
      onAuthenticated(response.user);
    } catch (submitError) {
      setError(submitError instanceof Error ? submitError.message : "认证失败");
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <main className="auth-page">
      <section className="auth-card">
        <div className="auth-brand-mark" aria-hidden="true">DD</div>
        <span className="panel-kicker">DeepDiligence</span>
        <h1>{mode === "login" ? "登录研究工作台" : "创建研究账号"}</h1>
        <p>登录后，你的对话、执行记录和研究产物会按账号持久保存。</p>

        <Segmented
          block
          onChange={(value) => {
            setMode(value as "login" | "register");
            setError("");
          }}
          options={[
            { label: "登录", value: "login" },
            { label: "注册", value: "register" }
          ]}
          value={mode}
        />

        <div className="auth-fields">
          {mode === "register" ? (
            <>
              <Input
                autoComplete="username"
                onChange={(event) => setUsername(event.target.value)}
                placeholder="用户名（3～32 位）"
                prefix={<UserOutlined />}
                size="large"
                value={username}
              />
              <Input
                autoComplete="email"
                onChange={(event) => setEmail(event.target.value)}
                placeholder="邮箱"
                prefix={<MailOutlined />}
                size="large"
                value={email}
              />
            </>
          ) : (
            <Input
              autoComplete="username"
              onChange={(event) => setLogin(event.target.value)}
              placeholder="用户名或邮箱"
              prefix={<UserOutlined />}
              size="large"
              value={login}
            />
          )}
          <Input.Password
            autoComplete={mode === "login" ? "current-password" : "new-password"}
            onChange={(event) => setPassword(event.target.value)}
            onPressEnter={() => void handleSubmit()}
            placeholder="密码（至少 8 位）"
            prefix={<LockOutlined />}
            size="large"
            value={password}
          />
        </div>

        {error ? <div className="auth-error">{error}</div> : null}
        <Button
          block
          loading={submitting}
          onClick={() => void handleSubmit()}
          size="large"
          type="primary"
        >
          {mode === "login" ? "登录" : "注册并登录"}
        </Button>
      </section>
    </main>
  );
}
