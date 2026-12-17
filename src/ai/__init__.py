"""HOSE AI Assistant modular package: data gateway, RAG knowledge, LLM clients, and chat persistence."""
from __future__ import annotations

from src.ai.assistant_service import AssistantReply, HOSEAIAssistantService
from src.ai.data_gateway import HOSEDataGateway
from src.ai.llm_client import (
    AI_PROVIDER_PRESETS,
    AIConfig,
    LLMClient,
    LLMError,
    clear_ai_config_from_env,
    load_ai_config,
    save_ai_config_to_env,
)
from src.ai.store import AIConversationStore, AIIsolationError, DEFAULT_AI_DB

__all__ = [
    "AI_PROVIDER_PRESETS",
    "AIConfig",
    "AIConversationStore",
    "AIIsolationError",
    "AssistantReply",
    "DEFAULT_AI_DB",
    "HOSEAIAssistantService",
    "HOSEDataGateway",
    "LLMClient",
    "LLMError",
    "clear_ai_config_from_env",
    "load_ai_config",
    "save_ai_config_to_env",
]
