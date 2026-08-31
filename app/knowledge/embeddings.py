from __future__ import annotations

import math
import os
from typing import Any

import requests
from dotenv import load_dotenv


load_dotenv()


class EmbeddingProvider:
    """
    本地 Embedding 服务访问层。

    使用 Docker 中运行的 multilingual-e5-small，
    通过 TEI 的 /embed 接口生成向量。

    约定：
    - 文档使用 passage: 前缀
    - 查询使用 query: 前缀
    - 输出向量维度为 384
    """

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        dimension: int | None = None,
        batch_size: int | None = None,
        timeout_seconds: float = 120.0,
    ) -> None:
        self.base_url = (
            base_url
            or os.getenv(
                "EMBEDDING_BASE_URL",
                "http://127.0.0.1:8080",
            )
        ).rstrip("/")

        self.model = (
            model
            or os.getenv(
                "EMBEDDING_MODEL",
                "intfloat/multilingual-e5-small",
            )
        )

        dimension_value = (
            dimension
            or os.getenv(
                "EMBEDDING_DIMENSION",
                "384",
            )
        )

        batch_size_value = (
            batch_size
            or os.getenv(
                "EMBEDDING_BATCH_SIZE",
                "10",
            )
        )

        self.dimension = int(dimension_value)
        self.batch_size = int(batch_size_value)
        self.timeout_seconds = timeout_seconds

        if self.dimension <= 0:
            raise ValueError(
                "EMBEDDING_DIMENSION 必须是正整数"
            )

        if self.batch_size <= 0:
            raise ValueError(
                "EMBEDDING_BATCH_SIZE 必须是正整数"
            )

        # 当前 TEI 容器的最大客户端批量数量是 32。
        if self.batch_size > 32:
            raise ValueError(
                "EMBEDDING_BATCH_SIZE 不能超过 32"
            )

        if self.timeout_seconds <= 0:
            raise ValueError(
                "timeout_seconds 必须是正数"
            )

        self.session = requests.Session()

    @staticmethod
    def _clean_text(
        text: str,
        field_name: str,
    ) -> str:
        """
        校验并清理文本。
        """
        if not isinstance(text, str):
            raise TypeError(
                f"{field_name} 必须是字符串"
            )

        clean_text = text.strip()

        if not clean_text:
            raise ValueError(
                f"{field_name} 不能为空"
            )

        return clean_text

    def _validate_vector(
        self,
        vector: Any,
        index: int,
    ) -> list[float]:
        """
        验证单个向量的类型、维度和数值。
        """
        if not isinstance(vector, list):
            raise TypeError(
                f"第 {index} 个 Embedding 不是 list"
            )

        if len(vector) != self.dimension:
            raise ValueError(
                f"第 {index} 个 Embedding 维度错误："
                f"期望 {self.dimension}，"
                f"实际 {len(vector)}"
            )

        normalized_vector: list[float] = []

        for value_index, value in enumerate(vector):
            if isinstance(value, bool):
                raise TypeError(
                    f"向量第 {value_index} 项不能是 bool"
                )

            if not isinstance(value, int | float):
                raise TypeError(
                    f"向量第 {value_index} 项不是数字"
                )

            float_value = float(value)

            if not math.isfinite(float_value):
                raise ValueError(
                    f"向量第 {value_index} 项不是有限数"
                )

            normalized_vector.append(float_value)

        return normalized_vector

    def _request(
        self,
        prepared_texts: list[str],
    ) -> list[list[float]]:
        """
        调用本地 TEI /embed 接口。
        """
        if not prepared_texts:
            return []

        try:
            response = self.session.post(
                f"{self.base_url}/embed",
                json={
                    "inputs": prepared_texts,
                    "truncate": True,
                },
                timeout=self.timeout_seconds,
            )

            response.raise_for_status()

        except requests.RequestException as exc:
            detail = ""

            if exc.response is not None:
                detail = exc.response.text[:1000]

            raise RuntimeError(
                "本地 Embedding 服务调用失败"
                + (f"：{detail}" if detail else "")
            ) from exc

        payload = response.json()

        if not isinstance(payload, list):
            raise RuntimeError(
                "Embedding 服务返回格式错误，"
                "最外层应该是 list"
            )

        if len(payload) != len(prepared_texts):
            raise RuntimeError(
                "Embedding 返回数量错误："
                f"输入 {len(prepared_texts)} 条，"
                f"返回 {len(payload)} 条"
            )

        return [
            self._validate_vector(vector, index)
            for index, vector in enumerate(payload)
        ]

    def embed_documents(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        """
        批量生成文档向量。

        调用方传入原始文本，本方法自动添加 passage: 前缀。
        """
        if not isinstance(texts, list):
            raise TypeError(
                "texts 必须是 list[str]"
            )

        if not texts:
            return []

        prepared_texts = [
            "passage: "
            + self._clean_text(
                text,
                f"texts[{index}]",
            )
            for index, text in enumerate(texts)
        ]

        vectors: list[list[float]] = []

        for start in range(
            0,
            len(prepared_texts),
            self.batch_size,
        ):
            batch = prepared_texts[
                start:start + self.batch_size
            ]

            vectors.extend(
                self._request(batch)
            )

        if len(vectors) != len(texts):
            raise RuntimeError(
                "Embedding 批处理结果数量不一致"
            )

        return vectors

    def embed_query(
        self,
        query: str,
    ) -> list[float]:
        """
        生成检索问题向量。

        调用方传入原始问题，本方法自动添加 query: 前缀。
        """
        clean_query = self._clean_text(
            query,
            "query",
        )

        vectors = self._request(
            [f"query: {clean_query}"]
        )

        return vectors[0]

    def close(self) -> None:
        """
        关闭 HTTP 连接池。
        """
        self.session.close()