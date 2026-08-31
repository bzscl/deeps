from app.knowledge.embeddings import (
    EmbeddingProvider,
)
from app.knowledge.milvus_store import (
    MilvusStore,
)


COLLECTION_NAME = (
    "deepsearch_local_embedding_test"
)


def main() -> None:
    provider = EmbeddingProvider()

    store = MilvusStore(
        collection_name=COLLECTION_NAME,
        dimension=provider.dimension,
    )

    if store.client.has_collection(
        collection_name=COLLECTION_NAME,
    ):
        store.client.drop_collection(
            collection_name=COLLECTION_NAME,
        )

    try:
        documents = [
            (
                "The company faces supply chain "
                "disruption and rising raw material costs."
            ),
            "今天阳光明媚，适合外出散步。",
            "企业应当建立内部控制和风险管理体系。",
            (
                "Database backups are performed "
                "every night."
            ),
        ]

        vectors = provider.embed_documents(
            documents
        )

        rows = [
            {
                "chunk_id": f"local-chunk-{index + 1}",
                "knowledge_base_id": "local-kb-001",
                "document_id": "local-doc-001",
                "embedding": vector,
            }
            for index, vector in enumerate(vectors)
        ]

        insert_result = store.insert_chunks(
            rows,
            flush=True,
        )

        print(
            "insert:",
            insert_result,
        )

        # 先用标量查询确认刚插入的数据已经对读取可见，再验证向量搜索。
        # 这样测试失败时可以区分“写入可见性”和“向量检索”两类问题。
        stored_rows = store.client.query(
            collection_name=COLLECTION_NAME,
            filter=(
                'knowledge_base_id == "local-kb-001"'
            ),
            output_fields=[
                "chunk_id",
                "knowledge_base_id",
                "document_id",
            ],
            consistency_level="Strong",
        )

        print(
            "stored rows:",
            stored_rows,
        )

        if len(stored_rows) != 4:
            raise RuntimeError(
                "Milvus 实际可见数据数量错误："
                f"{len(stored_rows)}"
            )

        query_vector = provider.embed_query(
            "企业面临哪些供应链风险？"
        )

        results = store.search(
            knowledge_base_id="local-kb-001",
            query_vector=query_vector,
            limit=4,
        )

        print(
            "search:",
            results,
        )

        if not results:
            raise RuntimeError(
                "Milvus 搜索结果为空"
            )

        top_chunk_ids = [
            result["chunk_id"]
            for result in results[:2]
        ]

        print(
            "Top 2 Chunk:",
            top_chunk_ids,
        )

        if "local-chunk-1" not in top_chunk_ids:
            raise RuntimeError(
                "目标英文 Chunk 没有进入 Top 2："
                f"{top_chunk_ids}"
            )

        print(
            "Embedding + Milvus test passed"
        )

    finally:
        provider.close()

        if store.client.has_collection(
            collection_name=COLLECTION_NAME,
        ):
            store.client.drop_collection(
                collection_name=COLLECTION_NAME,
            )


if __name__ == "__main__":
    main()
