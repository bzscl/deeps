"""
大模型初始化模块

负责从 .env 中读取模型配置，并创建项目统一复用的模型对象
后续主智能体和子智能体都从这里导入 model，避免在多个文件里重复加载环境变量
"""

import os

from dotenv import find_dotenv, load_dotenv
from langchain.chat_models import init_chat_model

# 从项目根目录加载 .env；模型配置因此可以在不改代码的情况下切换供应商。
# find_dotenv 会从当前目录向上查找 .env，适合脚本和 Web 服务从不同入口启动的场景
load_dotenv(find_dotenv())

# DeepSeek 兼容 OpenAI 协议，所以仍然使用 model_provider="openai"。
# 使用 OpenAI 兼容协议接入模型；模型名优先由 .env 中的 LLM_MODEL 控制。
# 保留 LLM_QWEN_MAX 作为兼容旧配置的回退变量。
model_name = os.getenv("LLM_MODEL") or os.getenv("LLM_QWEN_MAX") or "deepseek-v4-flash"

# 其他 Agent 模块统一导入这个实例，避免每个模块重复初始化模型。
model = init_chat_model(
    model=model_name,
    model_provider="openai",
)
