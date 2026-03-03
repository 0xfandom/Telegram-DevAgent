# memory.py — thin wrapper over supabase_mcp
from supabase_mcp import (
    init_db,
    save_message,
    get_conversation_history,
    clear_history,
    save_action,
    get_recent_actions,
    get_memory_summary,
)

__all__ = [
    "init_db",
    "save_message",
    "get_conversation_history",
    "clear_history",
    "save_action",
    "get_recent_actions",
    "get_memory_summary",
]