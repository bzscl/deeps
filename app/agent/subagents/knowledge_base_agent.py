"""Self-hosted private knowledge-base subagent configuration."""

from app.agent.prompts import sub_agents_content
from app.tools.knowledge_tools import (
    list_knowledge_bases,
    search_private_knowledge,
)

knowledge_base_agent = {
    "name": sub_agents_content["knowledge_base"]["name"],
    "description": sub_agents_content["knowledge_base"]["description"],
    "system_prompt": sub_agents_content["knowledge_base"]["system_prompt"],
    "tools": [list_knowledge_bases, search_private_knowledge],
}
