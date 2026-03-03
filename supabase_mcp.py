import os
import asyncio
import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger("supabase_mcp")

SUPABASE_ACCESS_TOKEN = os.getenv("SUPABASE_ACCESS_TOKEN")
SUPABASE_PROJECT_ID = os.getenv("SUPABASE_PROJECT_ID")

# Timeouts (seconds)
MCP_CALL_TIMEOUT = 30
MCP_CONNECT_TIMEOUT = 15

# thread pool for running MCP calls outside FastAPI's event loop
_executor = ThreadPoolExecutor(max_workers=4)


# Minimal env for subprocess — don't leak all secrets
_SUBPROCESS_ENV = {
    "PATH": os.environ.get("PATH", ""),
    "HOME": os.environ.get("HOME", ""),
    "NODE_PATH": os.environ.get("NODE_PATH", ""),
    "SUPABASE_ACCESS_TOKEN": SUPABASE_ACCESS_TOKEN or "",
}


def get_server_params() -> StdioServerParameters:
    return StdioServerParameters(
        command="npx",
        args=[
            "-y",
            "@supabase/mcp-server-supabase",
            "--access-token", SUPABASE_ACCESS_TOKEN or "",
        ],
        env=_SUBPROCESS_ENV,
    )


async def call_mcp_tool(tool_name: str, arguments: dict) -> str:
    server_params = get_server_params()
    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.call_tool(tool_name, arguments=arguments)
            return result.content[0].text


def _run_in_new_loop(tool_name: str, arguments: dict) -> str:
    """Runs async MCP call in a brand new event loop in a separate thread"""
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        return loop.run_until_complete(call_mcp_tool(tool_name, arguments))
    finally:
        loop.close()


def run_mcp_tool(tool_name: str, arguments: dict) -> str:
    """Always runs in separate thread — safe inside FastAPI/uvloop."""
    future = _executor.submit(_run_in_new_loop, tool_name, arguments)
    try:
        return future.result(timeout=MCP_CALL_TIMEOUT)
    except FutureTimeoutError:
        future.cancel()
        logger.error("MCP call '%s' timed out after %ds", tool_name, MCP_CALL_TIMEOUT)
        raise TimeoutError(f"MCP call '{tool_name}' timed out after {MCP_CALL_TIMEOUT}s")


def run_sql(query: str) -> list:
    result = run_mcp_tool("execute_sql", {
        "project_id": SUPABASE_PROJECT_ID,
        "query": query
    })

    # step 1 — unwrap outer JSON string encoding
    try:
        result = json.loads(result)
    except Exception:
        pass

    # step 2 — find JSON array directly (skip the wrapper text)
    match = re.search(r'(\[.*?\])\s*\n*</untrusted-data-', result, re.DOTALL)
    if match:
        raw_json = match.group(1).strip()
        if not raw_json:
            return []
        try:
            parsed = json.loads(raw_json)
            return parsed if isinstance(parsed, list) else [parsed]
        except Exception:
            return []

    # fallback — try finding any JSON array in the response
    match = re.search(r'(\[.*\])', result, re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group(1))
            return parsed if isinstance(parsed, list) else [parsed]
        except Exception:
            return []

    return []

def init_db() -> None:
    """Validate Supabase MCP connectivity."""
    try:
        run_mcp_tool("execute_sql", {
            "project_id": SUPABASE_PROJECT_ID,
            "query": "SELECT 1 as connected"
        })
        logger.info("Supabase MCP connected successfully")
    except Exception as e:
        logger.error("Supabase MCP connection failed: %s", e)
        raise


# ── SQL Safety ────────────────────────────────────────────────

def _escape_sql_string(value: str) -> str:
    """Escape a string for safe SQL interpolation in PostgreSQL.

    Uses dollar-quoting to avoid ALL injection vectors from single-quote
    and backslash escaping. The tag is unique enough to not collide with
    user content.
    """
    # Using dollar-quoting: $$value$$ — if value contains $$, use $tag$
    tag = "_safe_"
    while f"${tag}$" in value:
        tag += "x"
    return f"${tag}${value}${tag}$"


def _safe_int(value) -> int:
    """Safely cast to int — prevents injection via non-numeric strings."""
    return int(value)


# ── Conversation History ──────────────────────────────────────

def save_message(user_id: str, role: str, content: str) -> None:
    uid = _safe_int(user_id)
    run_sql(f"""
        INSERT INTO conversations (user_id, role, content)
        VALUES ({uid}, {_escape_sql_string(role)}, {_escape_sql_string(content)})
    """)


def get_conversation_history(user_id: str, limit: int = 10) -> list:
    uid = _safe_int(user_id)
    lim = _safe_int(limit)
    rows = run_sql(f"""
        SELECT role, content
        FROM conversations
        WHERE user_id = {uid}
        ORDER BY timestamp DESC
        LIMIT {lim}
    """)
    rows.reverse()
    return [{"role": r["role"], "content": r["content"]} for r in rows]


def clear_history(user_id: str) -> None:
    uid = _safe_int(user_id)
    run_sql(f"DELETE FROM conversations WHERE user_id = {uid}")


# ── Agent Actions ─────────────────────────────────────────────

def save_action(user_id: str, action_type: str, details: dict) -> None:
    uid = _safe_int(user_id)
    details_json = json.dumps(details)
    run_sql(f"""
        INSERT INTO agent_actions (user_id, action, details)
        VALUES ({uid}, {_escape_sql_string(action_type)}, {_escape_sql_string(details_json)}::jsonb)
    """)


def get_recent_actions(user_id: str, limit: int = 5) -> list:
    uid = _safe_int(user_id)
    lim = _safe_int(limit)
    rows = run_sql(f"""
        SELECT action, details, timestamp
        FROM agent_actions
        WHERE user_id = {uid}
        ORDER BY timestamp DESC
        LIMIT {lim}
    """)
    return [
        {
            "action": r["action"],
            "details": r["details"],
            "timestamp": r["timestamp"]
        }
        for r in rows
    ]


def get_memory_summary(user_id: str) -> str:
    actions = get_recent_actions(user_id)
    if not actions:
        return "No previous actions for this user."
    lines = ["=== AGENT MEMORY: What you have done for this user ==="]
    for action in actions:
        details = action["details"]
        if action["action"] == "pr_created":
            lines.append(
                f"- Created PR #{details.get('pr_number')} | "
                f"File: {details.get('file_path')} | "
                f"Branch: {details.get('branch')} | "
                f"PR URL: {details.get('pr_url')}"
            )
        elif action["action"] == "file_created":
            lines.append(f"- Created file: {details.get('file_path')}")
    return "\n".join(lines)


# ── Vector Operations ─────────────────────────────────────────

def save_embedding(file_path: str, content: str, embedding: list) -> None:
    embedding_str = json.dumps(embedding)
    run_sql(f"""
        INSERT INTO embeddings (file_path, content, embedding)
        VALUES ({_escape_sql_string(file_path)}, {_escape_sql_string(content)}, '{embedding_str}'::vector)
        ON CONFLICT (file_path)
        DO UPDATE SET
            content = EXCLUDED.content,
            embedding = EXCLUDED.embedding,
            updated_at = now()
    """)


def search_embeddings(query_embedding: list, top_k: int = 5) -> list:
    embedding_str = json.dumps(query_embedding)
    lim = _safe_int(top_k)
    return run_sql(f"""
        SELECT file_path, content,
               1 - (embedding <=> '{embedding_str}'::vector) as similarity
        FROM embeddings
        ORDER BY embedding <=> '{embedding_str}'::vector
        LIMIT {lim}
    """)


def get_embedding_count() -> int:
    rows = run_sql("SELECT COUNT(*) as count FROM embeddings")
    return int(rows[0]["count"]) if rows else 0


def upsert_embedding(file_path: str, content: str, embedding: list) -> None:
    save_embedding(file_path, content, embedding)