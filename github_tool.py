# github_tool.py — PyGithub operations (used by vector_memory for indexing)
import os
import re
import base64
import logging
from datetime import datetime
from github import Github, GithubException
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger("github_tool")

GITHUB_TOKEN = os.getenv("GITHUB_TOKEN")
GITHUB_REPO = os.getenv("GITHUB_REPO")

# Lazy init — don't crash on import if token missing
_github_client: Github | None = None


def _get_client() -> Github:
    global _github_client
    if _github_client is None:
        if not GITHUB_TOKEN:
            raise RuntimeError("GITHUB_TOKEN not set")
        _github_client = Github(GITHUB_TOKEN)
    return _github_client


def get_repo():
    return _get_client().get_repo(GITHUB_REPO)

# ── Phase 1: Get full repo structure ────────────────────────

def get_repo_structure() -> str:
    """Returns the full file/folder tree of the repo as a string."""
    repo = get_repo()
    tree = repo.get_git_tree(sha=repo.default_branch, recursive=True)

    structure = []
    for item in tree.tree:
        if item.type == "blob":
            structure.append(item.path)

    return "\n".join(structure)

# ── Phase 2: Read specific file content ─────────────────────

def read_file(file_path: str) -> str:
    """Read content of a specific file from the repo."""
    repo = get_repo()
    try:
        file = repo.get_contents(file_path)
        content = base64.b64decode(file.content).decode("utf-8")
        return content
    except GithubException as e:
        logger.warning("Could not read %s: %s", file_path, e)
        return f"Error reading {file_path}: {str(e)}"

# ── Helper ───────────────────────────────────────────────────

def get_files_in_folder(structure: str, folders: list) -> list:
    """Get all files that belong to specific folders."""
    all_files = structure.split("\n")
    relevant = []
    for file_path in all_files:
        for folder in folders:
            if file_path.startswith(folder + "/"):
                relevant.append(file_path)
    return relevant