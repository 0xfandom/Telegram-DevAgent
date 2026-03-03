# github_mcp.py — GitHub operations via MCP + REST API
# MCP for LLM-facing tool calls; REST for reliable push/PR operations.

import os
import re
import asyncio
import json
import base64
import logging
import requests
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger("github_mcp")

GITHUB_TOKEN = os.getenv("GITHUB_TOKEN")
GITHUB_REPO = os.getenv("GITHUB_REPO")

# Timeouts
MCP_CALL_TIMEOUT = 30   # seconds
REST_TIMEOUT = 30        # seconds for REST API calls

_executor = ThreadPoolExecutor(max_workers=4)

# Minimal env for subprocess — only what the MCP server needs
_MCP_ENV = {
    "PATH": os.environ.get("PATH", ""),
    "HOME": os.environ.get("HOME", ""),
    "NODE_PATH": os.environ.get("NODE_PATH", ""),
    "GITHUB_PERSONAL_ACCESS_TOKEN": GITHUB_TOKEN or "",
}


def get_owner_repo() -> tuple[str, str]:
    parts = (GITHUB_REPO or "").split("/")
    if len(parts) != 2 or not all(parts):
        raise ValueError(f"GITHUB_REPO must be 'owner/repo', got: {GITHUB_REPO!r}")
    return parts[0], parts[1]


def _get_headers() -> dict:
    return {
        "Authorization": f"token {GITHUB_TOKEN}",
        "Accept": "application/vnd.github.v3+json",
    }


def get_server_params() -> StdioServerParameters:
    return StdioServerParameters(
        command="npx",
        args=["-y", "@modelcontextprotocol/server-github"],
        env=_MCP_ENV,
    )


# ── MCP tool calls (for LLM-facing operations) ───────────────

async def call_github_tool(tool_name: str, arguments: dict) -> str:
    server_params = get_server_params()
    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.call_tool(tool_name, arguments=arguments)
            return result.content[0].text


def _run_in_new_loop(tool_name: str, arguments: dict) -> str:
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        return loop.run_until_complete(call_github_tool(tool_name, arguments))
    finally:
        loop.close()


def run_github_tool(tool_name: str, arguments: dict) -> str:
    """Run an MCP GitHub tool call with timeout."""
    future = _executor.submit(_run_in_new_loop, tool_name, arguments)
    try:
        return future.result(timeout=MCP_CALL_TIMEOUT)
    except FutureTimeoutError:
        future.cancel()
        logger.error("MCP call '%s' timed out after %ds", tool_name, MCP_CALL_TIMEOUT)
        raise TimeoutError(f"GitHub MCP call '{tool_name}' timed out")


def get_repo_structure() -> str:
    """Get full file tree of the repo as a flat string."""
    owner, repo = get_owner_repo()
    result = run_github_tool("get_file_contents", {
        "owner": owner,
        "repo": repo,
        "path": "",
    })
    try:
        items = json.loads(result)
        if isinstance(items, list):
            return "\n".join(
                item["path"] for item in items if item.get("type") == "file"
            )
        return result
    except Exception:
        return result


# ── REST API: detect default branch ───────────────────────────

def _get_default_branch() -> str:
    """Detect the repo's default branch (main, master, etc.)."""
    owner, repo = get_owner_repo()
    try:
        res = requests.get(
            f"https://api.github.com/repos/{owner}/{repo}",
            headers=_get_headers(),
            timeout=REST_TIMEOUT,
        )
        if res.status_code == 200:
            return res.json().get("default_branch", "main")
    except Exception as e:
        logger.warning("Could not detect default branch: %s — falling back to 'main'", e)
    return "main"


# ── REST API: multi-file push + single PR ─────────────────────

def push_files_and_create_pr(
    files: list[dict],
    task_description: str,
) -> dict:
    """
    Push multiple files to a SINGLE new branch and open ONE PR.

    Args:
        files: List of {"file_path": str, "code": str}
        task_description: Human-readable task description

    Returns:
        {"success": bool, "pr_url": str, "branch": str, "error": str?}
    """
    owner, repo = get_owner_repo()
    headers = _get_headers()
    default_branch = _get_default_branch()

    # Generate descriptive branch name
    timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
    clean_task = re.sub(r"[^a-zA-Z0-9\s]", "", task_description)
    clean_task = clean_task.strip().lower().replace(" ", "-")[:30]
    branch = f"agent/{clean_task}-{timestamp}" if clean_task else f"agent/task-{timestamp}"

    try:
        # 1. Get default branch SHA
        res = requests.get(
            f"https://api.github.com/repos/{owner}/{repo}/git/ref/heads/{default_branch}",
            headers=headers,
            timeout=REST_TIMEOUT,
        )
        if res.status_code != 200:
            return {"success": False, "error": f"Could not get {default_branch} SHA: {res.text}"}
        main_sha = res.json()["object"]["sha"]
        logger.info("Default branch '%s' SHA: %s", default_branch, main_sha[:12])

        # 2. Create new branch
        res = requests.post(
            f"https://api.github.com/repos/{owner}/{repo}/git/refs",
            headers=headers,
            json={"ref": f"refs/heads/{branch}", "sha": main_sha},
            timeout=REST_TIMEOUT,
        )
        if res.status_code not in (200, 201):
            return {"success": False, "error": f"Branch creation failed: {res.text}"}
        logger.info("Branch created: %s", branch)

        # 3. Push EACH file to the SAME branch
        for f in files:
            file_path = f["file_path"]
            code = f["code"]

            # Check if file already exists on the branch (need SHA for update)
            file_sha = None
            res = requests.get(
                f"https://api.github.com/repos/{owner}/{repo}/contents/{file_path}",
                headers=headers,
                params={"ref": branch},
                timeout=REST_TIMEOUT,
            )
            if res.status_code == 200:
                file_sha = res.json().get("sha")

            # Push file
            content_b64 = base64.b64encode(code.encode("utf-8")).decode("utf-8")
            payload = {
                "message": f"feat: update {file_path}",
                "content": content_b64,
                "branch": branch,
            }
            if file_sha:
                payload["sha"] = file_sha

            res = requests.put(
                f"https://api.github.com/repos/{owner}/{repo}/contents/{file_path}",
                headers=headers,
                json=payload,
                timeout=REST_TIMEOUT,
            )
            if res.status_code not in (200, 201):
                logger.error("Failed to push %s: %s", file_path, res.text)
                return {"success": False, "error": f"File push failed for {file_path}: {res.text}"}
            logger.info("Pushed: %s", file_path)

        # 4. Create single PR
        file_list = "\n".join(f"- `{f['file_path']}`" for f in files)
        pr_body = (
            f"## 🤖 AI Generated\n\n"
            f"**Task:** {task_description}\n\n"
            f"**Files changed:**\n{file_list}\n\n"
            f"---\n_Created by Telegram Dev Agent_"
        )
        res = requests.post(
            f"https://api.github.com/repos/{owner}/{repo}/pulls",
            headers=headers,
            json={
                "title": f"feat: {task_description[:60].strip()}",
                "body": pr_body,
                "head": branch,
                "base": default_branch,
            },
            timeout=REST_TIMEOUT,
        )
        if res.status_code not in (200, 201):
            return {"success": False, "error": f"PR creation failed: {res.text}"}

        pr_url = res.json()["html_url"]
        logger.info("PR created: %s", pr_url)
        return {"success": True, "pr_url": pr_url, "branch": branch}

    except requests.Timeout:
        logger.error("GitHub REST API timed out after %ds", REST_TIMEOUT)
        return {"success": False, "error": f"GitHub API timed out after {REST_TIMEOUT}s"}
    except Exception as e:
        logger.error("Unexpected error in push_files_and_create_pr: %s", e)
        return {"success": False, "error": str(e)}


# ── Legacy single-file push (kept for backward compatibility) ──

def push_code_and_create_pr(file_path: str, code: str, task_description: str) -> dict:
    """Push a single file. Wraps push_files_and_create_pr."""
    return push_files_and_create_pr(
        files=[{"file_path": file_path, "code": code}],
        task_description=task_description,
    )
