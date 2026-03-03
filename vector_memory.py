import os
import logging
from embedding import get_embedding_model
from github_tool import get_repo_structure, read_file
from supabase_mcp import (
    save_embedding,
    search_embeddings,
    get_embedding_count,
    upsert_embedding
)

logger = logging.getLogger("vector_memory")

SKIP_EXTENSIONS = [".png", ".jpg", ".jpeg", ".svg", ".ico", ".lock", ".log", ".env", ".git"]
CODE_EXTENSIONS = [".tsx", ".ts", ".jsx", ".js", ".py", ".css", ".html", ".json", ".md", ".sol"]
SKIP_FILES = ["package-lock.json", "yarn.lock", "pnpm-lock.yaml"]


def index_repo() -> dict:
    logger.info("Starting repo indexing...")
    model = get_embedding_model()
    structure = get_repo_structure()
    all_files = structure.split("\n")

    indexed = 0
    skipped = 0

    for file_path in all_files:
        if any(file_path.endswith(ext) for ext in SKIP_EXTENSIONS):
            skipped += 1
            continue
        if not any(file_path.endswith(ext) for ext in CODE_EXTENSIONS):
            skipped += 1
            continue
        if any(file_path.endswith(skip) for skip in SKIP_FILES):
            skipped += 1
            continue

        try:
            content = read_file(file_path)

            if len(content.strip()) < 20:
                skipped += 1
                continue

            if len(content) > 8000:
                content = content[:8000]

            embedding = model.encode(content).tolist()
            save_embedding(file_path, content, embedding)

            indexed += 1
            logger.info("Indexed: %s", file_path)

        except Exception as e:
            logger.warning("Skipped %s: %s", file_path, e)
            skipped += 1

    logger.info("Indexing complete: %d indexed, %d skipped", indexed, skipped)
    return {"indexed": indexed, "skipped": skipped}


def search_relevant_files(query: str, top_k: int = 5) -> str:
    count = get_embedding_count()
    if count == 0:
        return "No indexed files found. Run /index first."

    model = get_embedding_model()
    query_embedding = model.encode(query).tolist()
    results = search_embeddings(query_embedding, top_k)

    if not results:
        return "No relevant files found."

    context_parts = ["=== RELEVANT FILES FROM YOUR CODEBASE ==="]
    for result in results:
        context_parts.append(f"\n--- {result['file_path']} ---\n{result['content']}")

    logger.info("Found %d relevant files for: '%s'", len(results), query)
    return "\n".join(context_parts)


def update_file_in_index(file_path: str, content: str) -> None:
    if len(content) > 8000:
        content = content[:8000]
    model = get_embedding_model()
    embedding = model.encode(content).tolist()
    upsert_embedding(file_path, content, embedding)
    logger.info("Index updated for: %s", file_path)


def get_index_status() -> dict:
    count = get_embedding_count()
    return {"total_files_indexed": count}