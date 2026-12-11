import os
import re
from typing import Any

from dotenv import load_dotenv
from pymilvus import DataType, MilvusClient


load_dotenv()

class MilvusStore:
    """
    Milvus 向量存储层。

    只负责：
    1. 创建和加载 Collection
    2. 插入 Chunk 向量
    3. 根据知识库搜索向量
    4. 删除文档或知识库对应的向量

    Chunk 的正文、文件名、页码等信息仍然保存在 PostgreSQL。
    """

    def __init__(
        self,
        uri: str | None = None,
        token: str | None = None,
        collection_name: str | None = None,
        dimension: int | None = None,
    ) -> None:
        self.uri = uri or os.getenv(
            "MILVUS_URI",
            "http://127.0.0.1:19530",
        )

        self.token = token or os.getenv("MILVUS_TOKEN", "")

        self.collection_name = collection_name or os.getenv(
            "MILVUS_COLLECTION",
            "deepsearch_knowledge_chunks_v1",
        )

        dimension_value = dimension or os.getenv(
            "EMBEDDING_DIMENSION",
            "",
        )

        if not dimension_value:
            raise ValueError(
                "缺少 Embedding 维度，请配置 EMBEDDING_DIMENSION"
            )

        self.dimension = int(dimension_value)

        if self.dimension <= 0:
            raise ValueError("Embedding 维度必须是正整数")


        client_kwargs: dict[str, Any] = {
            "uri": self.uri,
        }

        if self.token:
            client_kwargs["token"] = self.token

        self.client = MilvusClient(**client_kwargs)
        self._initialized = False

    def initialize(self)-> None:
        """
        创建并加载 Collection。

        如果 Collection 已经存在，则直接加载；
        如果不存在，则创建 Schema 和 HNSW 索引。
        """
        if self._initialized:
            return

        exists = self.client.has_collection(
            collection_name=self.collection_name,
        )

        if not exists:
            schema = MilvusClient.create_schema(
                auto_id=False,
                enable_dynamic_field=False,
            )

            schema.add_field(
                field_name="chunk_id",
                datatype=DataType.VARCHAR,
                is_primary=True,
                max_length=64,
            )

            schema.add_field(
                field_name="knowledge_base_id",
                datatype=DataType.VARCHAR,
                max_length=64,
            )

            schema.add_field(
                field_name="document_id",
                datatype=DataType.VARCHAR,
                max_length=64,
            )

            schema.add_field(
                field_name="embedding",
                datatype=DataType.FLOAT_VECTOR,
                dim=self.dimension,
            )
            index_params = self.client.prepare_index_params()

            index_params.add_index(
                field_name="embedding",
                index_type="HNSW",
                metric_type="COSINE",
                params={
                    "M": 16,
                    "efConstruction": 200,
                },
            )

            self.client.create_collection(
                collection_name=self.collection_name,
                schema=schema,
                index_params=index_params,
            )

        self.client.load_collection(
            collection_name=self.collection_name,
        )

        self._initialized = True

    @staticmethod
    def _validate_filter_value(value: str, field_name: str) -> str:
        """
        校验将要放入 Milvus filter 表达式的 ID。

        当前项目的 ID 应该使用 UUID 字符串。
        这里同时允许字母、数字、下划线和连字符，
        方便使用 smoke test 中的 chunk-001 这类 ID。
        """
        if not isinstance(value, str):
            raise TypeError(f"{field_name} 必须是字符串")

        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", value):
            raise ValueError(
                f"{field_name} 包含非法字符：{value}"
            )

        return value

    def _validate_vector(
        self,
        vector: list[float],
        field_name: str = "embedding",
    ) -> None:
        """
        确认向量维度与 Collection 设计一致。
        """
        if not isinstance(vector, list):
            raise TypeError(f"{field_name} 必须是 list")

        if len(vector) != self.dimension:
            raise ValueError(
                f"{field_name} 维度错误："
                f"期望 {self.dimension}，"
                f"实际 {len(vector)}"
            )

        for value in vector:
            if not isinstance(value, int | float):
                raise TypeError(
                    f"{field_name} 中包含非数字元素：{value}"
                )


    def insert_chunks(
        self,
        rows: list[dict[str, Any]],
        flush: bool = False,
    ) -> dict[str, Any]:
        """
        批量写入 Chunk 向量。

        每一行至少包含：

        {
            "chunk_id": "...",
            "knowledge_base_id": "...",
            "document_id": "...",
            "embedding": [...]
        }
        """
        if not rows:
            return {
                "insert_count": 0,
                "ids": [],
            }

        self.initialize()

        normalized_rows: list[dict[str, Any]] = []

        for row in rows:
            required_fields = [
                "chunk_id",
                "knowledge_base_id",
                "document_id",
                "embedding",
            ]

            missing_fields = [
                field
                for field in required_fields
                if field not in row
            ]

            if missing_fields:
                raise ValueError(
                    f"Chunk 缺少字段：{missing_fields}"
                )

            chunk_id = self._validate_filter_value(
                str(row["chunk_id"]),
                "chunk_id",
            )

            knowledge_base_id = self._validate_filter_value(
                str(row["knowledge_base_id"]),
                "knowledge_base_id",
            )

            document_id = self._validate_filter_value(
                str(row["document_id"]),
                "document_id",
            )

            embedding = row["embedding"]

            self._validate_vector(embedding)

            normalized_rows.append(
                {
                    "chunk_id": chunk_id,
                    "knowledge_base_id": knowledge_base_id,
                    "document_id": document_id,
                    "embedding": embedding,
                }
            )

        result = self.client.insert(
            collection_name=self.collection_name,
            data=normalized_rows,
        )

        # Milvus 的 insert 完成后，新数据在默认一致性级别下可能不会立刻
        # 对搜索可见。测试或一个文档的全部 Chunk 入库完成时可以主动
        # flush；批量生产入库时不要在每个小批次后频繁 flush。
        if flush:
            self.client.flush(
                collection_name=self.collection_name,
            )

        return result

    def search(
        self,
        knowledge_base_id: str,
        query_vector: list[float],
        limit: int = 8,
    ) -> list[dict[str, Any]]:
        """
        在指定知识库中进行向量检索。

        返回 chunk_id、document_id、相似度和知识库 ID。
        正文需要之后根据 chunk_id 去 PostgreSQL 查询。
        """
        if limit <= 0:
            raise ValueError("limit 必须是正整数")

        self.initialize()

        safe_knowledge_base_id = self._validate_filter_value(
            knowledge_base_id,
            "knowledge_base_id",
        )

        self._validate_vector(
            query_vector,
            "query_vector",
        )

        raw_results = self.client.search(
            collection_name=self.collection_name,
            data=[query_vector],
            filter=(
                "knowledge_base_id "
                f'== "{safe_knowledge_base_id}"'
            ),
            limit=limit,
            output_fields=[
                "chunk_id",
                "knowledge_base_id",
                "document_id",
            ],
            search_params={
                "metric_type": "COSINE",
                "params": {
                    "ef": max(64, limit),
                },
            },
            # 保证本次搜索可以读取调用前已经完成的写入。
            consistency_level="Strong",
        )

        if not raw_results:
            return []

        hits = raw_results[0]
        results: list[dict[str, Any]] = []

        for hit in hits:
            entity = hit.get("entity", {})

            results.append(
                {
                    "chunk_id": entity.get(
                        "chunk_id",
                        hit.get("id"),
                    ),
                    "knowledge_base_id": entity.get(
                        "knowledge_base_id",
                    ),
                    "document_id": entity.get(
                        "document_id",
                    ),
                    "score": hit.get("distance"),
                }
            )

        return results

    def delete_document(
        self,
        document_id: str,
    ) -> dict[str, Any]:
        """
        删除一个文档对应的所有向量。
        """
        self.initialize()

        safe_document_id = self._validate_filter_value(
            document_id,
            "document_id",
        )

        return self.client.delete(
            collection_name=self.collection_name,
            filter=(
                "document_id "
                f'== "{safe_document_id}"'
            ),
        )

    def delete_chunks(self, chunk_ids: list[str]) -> None:
        """Remove only retired or unpublished vectors during a ready-index swap."""
        if not chunk_ids:
            return
        self.initialize()
        for offset in range(0, len(chunk_ids), 500):
            ids = [self._validate_filter_value(value, "chunk_id") for value in chunk_ids[offset:offset + 500]]
            self.client.delete(collection_name=self.collection_name, ids=ids)

    def delete_knowledge_base(
        self,
        knowledge_base_id: str,
    ) -> dict[str, Any]:
        """
        删除一个知识库对应的所有向量。
        """
        self.initialize()

        safe_knowledge_base_id = self._validate_filter_value(
            knowledge_base_id,
            "knowledge_base_id",
        )

        return self.client.delete(
            collection_name=self.collection_name,
            filter=(
                "knowledge_base_id "
                f'== "{safe_knowledge_base_id}"'
            ),
        )

