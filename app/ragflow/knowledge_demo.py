"""
RAGFlow 知识库 Dataset 操作示例

演示如何通过 RAGFlow SDK 创建知识库 Dataset、上传本地文档。
本文件用于理解 RAGFlow 页面背后的 API 调用流程：知识库负责存文档，
聊天助手负责对外问答，会话负责承接一次具体提问。这里不会直接注册为 Agent 工具。
"""

from pathlib import Path

from ragflow_sdk import RAGFlow

from app.ragflow.rag_config import _load_ragflow_env

# RAGFlow SDK 的入口客户端，后续 Dataset、Chat、Session 操作都从这里发起
api_key, base_url = _load_ragflow_env()
ragflow_client = RAGFlow(api_key=api_key, base_url=base_url)


def create_knowledge_base(knowledge_base_name, description):
    """
    通过代码创建 RAGFlow 知识库

    知识库名称和描述要写准确：后续聊天助手会绑定知识库，
    Agent 又会根据助手描述和关联知识库来判断该问哪个助手。
    :param knowledge_base_name: 知识库名称
    :param description: 知识库描述
    """
    # RAGFlow SDK 中知识库通常对应 Dataset；Chat 会再绑定一个或多个 Dataset 对外提供问答
    # embedding_model 需要和 RAGFlow 页面中可用的模型供应商配置保持一致
    ds = ragflow_client.create_dataset(
        name=knowledge_base_name,
        description=description,
        embedding_model="text-embedding-v3@Tongyi-Qianwen",  #只有这个是必须的，其他都是可选的
    )
    print(f"创建知识库成功：{ds},{ds.id}")
    return ds.id


def get_knowledge_base(kb_id):
    """
    根据知识库 ID 获取 RAGFlow Dataset 对象

    :param kb_id: RAGFlow 知识库 ID，也就是 Dataset ID
    :return: Dataset 对象
    """
    datasets = ragflow_client.list_datasets(id=kb_id, page=1, page_size=10)
    if not datasets:
        raise ValueError(f"未找到知识库，kb_id={kb_id}")
    return datasets[0]


def upload_file_to_knowledge_base(
    kb_id,
    file_paths,
    parse_after_upload=True,
    wait_for_parse=True,
):
    """
    向指定知识库上传一个或多个本地文件

    默认会在上传后触发解析。解析成功后，RAGFlow 会完成文本切片、embedding 向量化和索引构建，
    后续聊天助手或 retrieve 接口才能检索到这些文档内容。
    :param kb_id: RAGFlow 知识库 ID，也就是 Dataset ID
    :param file_paths: 本地文件路径列表
    :param parse_after_upload: 是否上传后立即触发解析
    :param wait_for_parse: 是否等待解析完成；False 时只提交异步解析任务
    :return: wait_for_parse=True 时返回解析结果；否则返回文档 ID 列表
    """
    # 先根据知识库 ID 查询 Dataset 对象，确认文件会上传到目标知识库
    dataset = get_knowledge_base(kb_id)
    if isinstance(file_paths, (str, Path)):
        file_paths = [file_paths]
    if not file_paths:
        raise ValueError("file_paths 不能为空")

    # RAGFlow upload_documents 接收的是文档字典列表：
    # display_name/name 用于页面展示，blob 存放文件二进制内容
    document_list = []
    file_names = []
    for file_path in file_paths:
        path = Path(file_path)
        if not path.is_file():
            raise FileNotFoundError(f"文件不存在：{path}")

        file_name = path.name
        file_names.append(file_name)
        with path.open("rb") as f:
            blob = f.read()
            document_list.append(
                {"display_name": file_name, "name": file_name, "blob": blob}
            )

    # 上传文件只是把原始文件放进知识库，还不能直接用于检索问答。
    uploaded_documents = dataset.upload_documents(document_list)
    print(f"上传文件成功：{', '.join(file_names)}")

    # 上传后需要先拿到文档 ID，解析接口要求传入 document_ids。
    document_ids = get_document_ids(uploaded_documents)
    if not document_ids:
        documents = find_documents_by_names(dataset, file_names)
        document_ids = get_document_ids(documents)
    if not document_ids:
        raise ValueError("文件已上传，但没有查询到对应文档，无法触发解析")

    if not parse_after_upload:
        return document_ids

    return parse_documents_in_knowledge_base(
        kb_id,
        document_ids,
        wait_for_parse=wait_for_parse,
    )


def get_document_ids(documents):
    """
    从 RAGFlow Document 对象列表中提取文档 ID

    :param documents: RAGFlow Document 对象列表，也可能是 None
    :return: 文档 ID 列表
    """
    if not documents:
        return []

    document_ids = []
    for document in documents:
        document_id = getattr(document, "id", None)
        if document_id:
            document_ids.append(document_id)
    return document_ids


def find_documents_by_names(dataset, file_names):
    """
    根据文件名从 Dataset 中查找文档对象

    某些 SDK 版本或异常响应下，upload_documents 可能拿不到文档 ID，
    因此这里用文件名回查刚上传的文档作为兜底。
    :param dataset: RAGFlow Dataset 对象
    :param file_names: 文件名列表
    :return: Document 对象列表
    """
    matched_documents = []
    seen_ids = set()

    for file_name in file_names:
        documents = dataset.list_documents(keywords=file_name, page=1, page_size=30)
        for document in documents:
            document_id = getattr(document, "id", None)
            if not document_id or document_id in seen_ids:
                continue

            document_name = getattr(document, "name", None)
            display_name = getattr(document, "display_name", None)
            if file_name in (document_name, display_name):
                matched_documents.append(document)
                seen_ids.add(document_id)

    return matched_documents


def parse_documents_in_knowledge_base(kb_id, document_ids, wait_for_parse=True):
    """
    触发知识库中文档解析

    解析由 RAGFlow 服务端完成，包含文本切片、embedding 向量化和索引构建。
    :param kb_id: RAGFlow 知识库 ID，也就是 Dataset ID
    :param document_ids: 需要解析的文档 ID 列表
    :param wait_for_parse: 是否等待解析结束
    :return: wait_for_parse=True 时返回解析状态列表；否则返回文档 ID 列表
    """
    if not document_ids:
        raise ValueError("document_ids 不能为空")

    dataset = get_knowledge_base(kb_id)
    if wait_for_parse and hasattr(dataset, "parse_documents"):
        result = dataset.parse_documents(document_ids)
        for doc_id, status, chunk_count, token_count in result:
            print(
                f"文档解析完成：id={doc_id}, 状态={status}, "
                f"切片数={chunk_count}, token数={token_count}"
            )
        return result

    dataset.async_parse_documents(document_ids)
    if wait_for_parse:
        print("当前 SDK 没有同步解析等待方法，已改为提交异步解析任务")
    print(f"已提交异步解析任务：{document_ids}")
    return document_ids


def retrieve_from_knowledge_base(kb_id, question, page_size=5):
    """
    从指定知识库检索切片，用于验证上传并解析后的文件是否可被命中

    :param kb_id: RAGFlow 知识库 ID，也就是 Dataset ID
    :param question: 检索问题
    :param page_size: 返回切片数量
    :return: RAGFlow 返回的 Chunk 列表
    """
    chunks = ragflow_client.retrieve(
        question=question,
        dataset_ids=[kb_id],
        page_size=page_size,
    )
    for chunk in chunks:
        print(chunk)
    return chunks


def create_chat_for_knowledge_base(chat_name, kb_id):
    """
    创建一个绑定指定知识库的 RAGFlow Chat 助手

    当前项目的 RAGFlow 子智能体会先查询 Chat 助手列表，再向 Chat 助手提问。
    因此知识库文档解析完成后，还需要有一个绑定该知识库的 Chat 助手，
    app/tools/ragflow_tools.py 才能通过助手名称使用这份知识库。
    :param chat_name: Chat 助手名称
    :param kb_id: RAGFlow 知识库 ID，也就是 Dataset ID
    :return: Chat 助手 ID
    """
    chat = ragflow_client.create_chat(name=chat_name, dataset_ids=[kb_id])
    print(f"创建 Chat 助手成功：{chat.name},{chat.id}")
    return chat.id


if __name__ == "__main__":
    # 本地调试入口：按需取消注释。真实使用时换成自己的知识库名称、描述和本地文件路径。
    # kb_id = create_knowledge_base(
    #     "电商行业知识库",
    #     "存放电商运营、转化、用户增长相关文档",
    # )
    # upload_file_to_knowledge_base(
    #     kb_id,
    #     [r"D:\docs\example.pdf"],
    #     parse_after_upload=True,
    #     wait_for_parse=True,
    # )
    # create_chat_for_knowledge_base("电商行业助手", kb_id)
    pass
