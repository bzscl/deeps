"""账号安全工具：负责密码哈希、密码校验和登录会话 Token 处理。"""

from __future__ import annotations

import base64
import hashlib
import hmac
import secrets


# scrypt 参数会和哈希结果一起保存，后续即使调整默认参数，旧密码也仍然可以验证。
SCRYPT_N = 2**14
SCRYPT_R = 8
SCRYPT_P = 1
SCRYPT_DKLEN = 32


def _b64encode(value: bytes) -> str:
    """编码成适合写入数据库文本字段的无填充 URL-safe Base64。"""
    return base64.urlsafe_b64encode(value).decode("ascii").rstrip("=")


def _b64decode(value: str) -> bytes:
    """补回 Base64 填充字符并解码。"""
    return base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))


def hash_password(password: str) -> str:
    """使用随机盐和 scrypt 哈希密码，数据库中不会保存明文密码。"""
    # 每个用户使用独立随机盐，避免相同密码产生相同哈希。
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=SCRYPT_N,
        r=SCRYPT_R,
        p=SCRYPT_P,
        dklen=SCRYPT_DKLEN,
    )
    # 将算法、参数、盐和摘要放在同一字符串中，验证时不依赖额外字段。
    return f"scrypt${SCRYPT_N}${SCRYPT_R}${SCRYPT_P}${_b64encode(salt)}${_b64encode(digest)}"


def verify_password(password: str, encoded_hash: str) -> bool:
    """根据哈希字符串中的参数重新计算摘要，并使用恒定时间比较结果。"""
    try:
        algorithm, n, r, p, salt, expected = encoded_hash.split("$", 5)
        if algorithm != "scrypt":
            return False
        digest = hashlib.scrypt(
            password.encode("utf-8"),
            salt=_b64decode(salt),
            n=int(n),
            r=int(r),
            p=int(p),
            dklen=len(_b64decode(expected)),
        )
        # compare_digest 可以降低普通字符串比较带来的时序侧信道风险。
        return hmac.compare_digest(digest, _b64decode(expected))
    except (TypeError, ValueError):
        # 数据库中的哈希格式损坏时按验证失败处理，不向调用方暴露解析细节。
        return False


def create_session_token() -> str:
    """生成高熵登录 Token；原始值只返回给浏览器 Cookie。"""
    return secrets.token_urlsafe(48)


def hash_session_token(token: str) -> str:
    """登录 Token 入库前做 SHA-256，数据库泄露时不会直接暴露有效 Cookie。"""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()
