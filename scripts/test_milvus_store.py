from app.knowledge.milvus_store import MilvusStore


def main() -> None:
    store = MilvusStore(
        collection_name="deepsearch_milvus_store_test",
        dimension=4,
    )

    store.initialize()
    print("collection initialized")

    rows = [
        {
            "chunk_id": "store-chunk-001",
            "knowledge_base_id": "store-kb-001",
            "document_id": "store-doc-001",
            "embedding": [1.0, 0.0, 0.0, 0.0],
        },
        {
            "chunk_id": "store-chunk-002",
            "knowledge_base_id": "store-kb-001",
            "document_id": "store-doc-001",
            "embedding": [0.0, 1.0, 0.0, 0.0],
        },
    ]

    insert_result = store.insert_chunks(rows)
    print("insert:", insert_result)

    results = store.search(
        knowledge_base_id="store-kb-001",
        query_vector=[1.0, 0.0, 0.0, 0.0],
        limit=2,
    )

    print("search:", results)

    if not results:
        raise RuntimeError("搜索结果为空")

    if results[0]["chunk_id"] != "store-chunk-001":
        raise RuntimeError(
            f"最相似结果错误：{results[0]}"
        )

    delete_result = store.delete_document(
        document_id="store-doc-001",
    )
    print("delete:", delete_result)

    print("MilvusStore test finished")


if __name__ == "__main__":
    main()