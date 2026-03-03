# agents.py — Production-hardened multi-agent pipeline
import os
import time
import logging
from dotenv import load_dotenv
from crewai import Agent, Task, Crew, Process
from crewai.llm import LLM
from crewai.mcp import MCPServerStdio
from crewai.tools import tool

from embedding import get_embedding_model
from supabase_mcp import search_embeddings, get_memory_summary
from github_mcp import get_repo_structure, push_files_and_create_pr

load_dotenv()

logger = logging.getLogger("agents")

# ── LLM config ────────────────────────────────────────────────
# Separate configs: planner needs precision (low temp), coder needs room.

planner_llm = LLM(
    model="cerebras/gpt-oss-120b",
    api_key=os.getenv("CEREBRAS_API_KEY"),
    temperature=0.2,
    max_tokens=2048,
)

coder_llm = LLM(
    model="cerebras/gpt-oss-120b",
    api_key=os.getenv("CEREBRAS_API_KEY"),
    temperature=0.2,
    max_tokens=8192,
)

# ── Retry / safety config ────────────────────────────────────

MAX_KICKOFF_RETRIES = 3
RETRY_BASE_DELAY = 10       # seconds, exponential backoff
INTER_AGENT_DELAY = 5       # pause between planner → coder to let TPM reset
MAX_SEARCH_CONTENT = 2000   # chars per file in search results
SEARCH_TOP_K = 3

# ── Repo config ───────────────────────────────────────────────

GITHUB_OWNER = os.getenv("GITHUB_REPO", "/").split("/")[0]
GITHUB_REPO_NAME = os.getenv("GITHUB_REPO", "/").split("/")[1]

# ── MCP servers — minimal env (don't leak all secrets to subprocess) ──

_MCP_ENV = {
    "PATH": os.environ.get("PATH", ""),
    "HOME": os.environ.get("HOME", ""),
    "NODE_PATH": os.environ.get("NODE_PATH", ""),
    "GITHUB_PERSONAL_ACCESS_TOKEN": os.getenv("GITHUB_TOKEN", ""),
}

_SUPABASE_MCP_ENV = {
    "PATH": os.environ.get("PATH", ""),
    "HOME": os.environ.get("HOME", ""),
    "NODE_PATH": os.environ.get("NODE_PATH", ""),
    "SUPABASE_ACCESS_TOKEN": os.getenv("SUPABASE_ACCESS_TOKEN", ""),
}

github_mcp = MCPServerStdio(
    command="npx",
    args=["-y", "@modelcontextprotocol/server-github"],
    env=_MCP_ENV,
    cache_tools_list=True,
)

supabase_mcp = MCPServerStdio(
    command="npx",
    args=[
        "-y",
        "@supabase/mcp-server-supabase",
        "--access-token",
        os.getenv("SUPABASE_ACCESS_TOKEN", ""),
    ],
    env=_SUPABASE_MCP_ENV,
    cache_tools_list=True,
)


# ── Tools ─────────────────────────────────────────────────────

@tool("Search Codebase")
def search_codebase_tool(query: str) -> str:
    """Semantic search across indexed repository files via Supabase pgvector."""
    try:
        model = get_embedding_model()
        embedding = model.encode(query).tolist()
        results = search_embeddings(embedding, top_k=SEARCH_TOP_K)
        if not results:
            return "No relevant files found. Run /index first."
        parts = ["=== RELEVANT FILES FROM CODEBASE ==="]
        for r in results:
            content = r["content"][:MAX_SEARCH_CONTENT]
            parts.append(f"\n--- {r['file_path']} ---\n{content}")
        return "\n".join(parts)
    except Exception as e:
        logger.error("Codebase search failed: %s", e)
        return f"Search failed: {str(e)}"


# ── Agents ────────────────────────────────────────────────────

planner_agent = Agent(
    role="Senior Tech Planner",
    goal=(
        "Analyze the user's task and existing codebase. "
        "Create a precise plan — what files to modify and what to add."
    ),
    backstory=(
        f"You are a senior software architect. You NEVER write code. "
        f"You ONLY work on GitHub owner='{GITHUB_OWNER}' repo='{GITHUB_REPO_NAME}'. "
        "Before planning you ALWAYS: "
        "1. Use Search Codebase to find relevant existing code "
        f"2. Use get_file_contents with owner='{GITHUB_OWNER}' repo='{GITHUB_REPO_NAME}' to read files "
        "3. Use list_pull_requests to find existing open PRs "
    ),
    llm=planner_llm,
    mcps=[github_mcp, supabase_mcp],
    tools=[search_codebase_tool],
    verbose=True,
    allow_delegation=False,
    max_iter=5,
    max_rpm=25,
)

coder_agent = Agent(
    role="Senior Software Developer",
    goal=(
        "Implement the planner's specification with clean, production-ready code. "
        "Output MUST be in FILE_PATH/CODE_START/CODE_END format."
    ),
    backstory=(
        f"You are a senior developer. "
        f"You ONLY work on GitHub owner='{GITHUB_OWNER}' repo='{GITHUB_REPO_NAME}'. "
        "Before writing you ALWAYS: "
        f"1. Use get_file_contents with owner='{GITHUB_OWNER}' repo='{GITHUB_REPO_NAME}' "
        "   to read the FULL current content of every file you modify "
        "2. Use Search Codebase to find patterns and style to follow "
        "You EXTEND existing code — NEVER rewrite from scratch. "
        "You output the COMPLETE file content, not just the changes."
    ),
    llm=coder_llm,
    mcps=[github_mcp],
    tools=[search_codebase_tool],
    verbose=True,
    allow_delegation=False,
    max_iter=8,
    max_rpm=25,
)


# ── Task factories ────────────────────────────────────────────

def create_plan_task(user_task: str, user_id: str,
                     repo_structure: str, memory_summary: str) -> Task:
    return Task(
        description=f"""
Create a concise implementation plan.

USER TASK: {user_task}
REPO STRUCTURE: {repo_structure}
GITHUB REPO: owner={GITHUB_OWNER} repo={GITHUB_REPO_NAME}

PREVIOUS ACTIONS FOR THIS USER:
{memory_summary}

Steps:
1. list_pull_requests owner={GITHUB_OWNER} repo={GITHUB_REPO_NAME}
2. get_file_contents owner={GITHUB_OWNER} repo={GITHUB_REPO_NAME} for relevant files

Output ONLY:
- File path to modify
- What to add (2-3 sentences max)
- Branch to reuse if exists
        """,
        agent=planner_agent,
        expected_output=(
            "3-5 bullet points max. File path, what to add. NO code examples. NO long explanations."
        ),
    )


def create_code_task(user_task: str) -> Task:
    return Task(
        description=f"""
Implement the planner's specification.

ORIGINAL TASK: {user_task}

GITHUB REPO — ALWAYS USE THESE:
  owner: {GITHUB_OWNER}
  repo:  {GITHUB_REPO_NAME}

CRITICAL steps:
1. Use get_file_contents with owner={GITHUB_OWNER} repo={GITHUB_REPO_NAME}
   to read EVERY file you will modify FIRST
2. Write code that EXTENDS the existing file — never rewrite from scratch
3. Output the COMPLETE file content

Output format — STRICTLY follow this for each file:

FILE_PATH: script.js
CODE_START
complete file content here
CODE_END

Rules:
- No markdown code blocks
- No explanations outside the format
- Repeat format for each file if multiple files needed
        """,
        agent=coder_agent,
        expected_output="Complete file contents in FILE_PATH/CODE_START/CODE_END format.",
    )


# ── Output parsing & validation ───────────────────────────────

def parse_crew_output(raw: str) -> list[dict]:
    """Parse FILE_PATH/CODE_START/CODE_END blocks from crew output."""
    files: list[dict] = []
    parts = raw.split("FILE_PATH:")
    for part in parts[1:]:
        try:
            lines = part.strip().split("\n")
            file_path = lines[0].strip()

            # Validate file path — reject anything suspicious
            if not file_path or ".." in file_path or file_path.startswith("/"):
                logger.warning("Rejected suspicious file path: %s", file_path)
                continue

            if "CODE_START" in part and "CODE_END" in part:
                code = part.split("CODE_START")[1].split("CODE_END")[0].strip()
                if len(code) < 5:
                    logger.warning("Skipping near-empty code for %s", file_path)
                    continue
                files.append({"file_path": file_path, "code": code})
                logger.info("Parsed file: %s (%d chars)", file_path, len(code))
        except Exception as e:
            logger.warning("Parse error in crew output: %s", e)
    return files


def validate_parsed_files(files: list[dict], repo_structure: str) -> list[dict]:
    """Warn if parsed file paths don't exist in repo (new files are OK)."""
    known_paths = set(repo_structure.strip().split("\n"))
    validated = []
    for f in files:
        if f["file_path"] not in known_paths:
            logger.info("New file (not in repo): %s", f["file_path"])
        validated.append(f)
    return validated


# ── Retry helpers ─────────────────────────────────────────────

def _is_retryable(e: Exception) -> bool:
    err = str(e).lower()
    return any(k in err for k in (
        "rate_limit", "429", "too many requests",
        "none or empty", "invalid response",
    ))


# ── Main pipeline ─────────────────────────────────────────────

def run_agent_pipeline(user_task: str, user_id: str) -> dict:
    """
    Two-agent CrewAI pipeline: Planner → Coder → Push all files in one PR.

    Returns: {success, pr_url, branch, raw}
    """
    logger.info("Starting CrewAI pipeline for user %s: %s", user_id, user_task[:80])

    # 1. Fetch repo structure
    logger.info("Fetching repository structure...")
    structure = get_repo_structure()

    # 2. Fetch agent memory for this user
    memory_summary = "No previous actions."
    try:
        memory_summary = get_memory_summary(user_id)
    except Exception as e:
        logger.warning("Could not fetch memory for user %s: %s", user_id, e)

    plan_task = create_plan_task(user_task, user_id, structure, memory_summary)
    code_task = create_code_task(user_task)

    # 3. Run crew with retry logic
    crew = Crew(
        agents=[planner_agent, coder_agent],
        tasks=[plan_task, code_task],
        process=Process.sequential,
        verbose=True,
    )

    result = None
    for attempt in range(1, MAX_KICKOFF_RETRIES + 1):
        try:
            logger.info("Crew kickoff attempt %d/%d", attempt, MAX_KICKOFF_RETRIES)
            result = crew.kickoff()
            break
        except Exception as e:
            if _is_retryable(e) and attempt < MAX_KICKOFF_RETRIES:
                wait = RETRY_BASE_DELAY * attempt
                logger.warning(
                    "Retryable error on attempt %d: %s — waiting %ds",
                    attempt, e, wait,
                )
                time.sleep(wait)
            else:
                logger.error("Crew kickoff failed (non-retryable): %s", e)
                raise

    if result is None:
        return {
            "success": False, "pr_url": "", "branch": "",
            "raw": "Pipeline failed after all retries.",
        }

    raw_output = str(result)
    logger.info("Crew output length: %d chars", len(raw_output))

    # 4. Parse and validate coder output
    files = parse_crew_output(raw_output)
    if not files:
        logger.error("No files parsed from coder output")
        return {"success": False, "pr_url": "", "branch": "", "raw": raw_output}

    files = validate_parsed_files(files, structure)

    # 5. Push ALL files in a single branch + single PR
    logger.info("Pushing %d file(s) to GitHub...", len(files))
    push_result = push_files_and_create_pr(
        files=files,
        task_description=user_task,
    )

    if push_result["success"]:
        logger.info("PR created: %s", push_result["pr_url"])
    else:
        logger.error("Push failed: %s", push_result.get("error"))

    return {
        "success": push_result["success"],
        "pr_url": push_result.get("pr_url", ""),
        "branch": push_result.get("branch", ""),
        "raw": raw_output,
    }
