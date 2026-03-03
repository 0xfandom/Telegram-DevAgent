# Telegram GitHub Dev Agent

A production-ready Telegram bot that acts as an autonomous AI developer. Send it a coding task in plain English and it spins up a **multi-agent CrewAI pipeline** that reads your codebase, writes the code, and opens a **GitHub Pull Request** — all without leaving Telegram.

---

## What It Does

| User sends... | Bot does... |
|---|---|
| `"Add a high score system"` | Plans + codes the feature, pushes to a new branch, opens a PR |
| `"Show me script.js"` | Reads the file from GitHub and replies with the content |
| `/index` | Embeds the whole repo into Supabase pgvector for semantic search |
| `/status` | Shows how many files are currently indexed |
| `/clear` | Wipes conversation memory for the user |

---

## Architecture

```
Telegram User
     │
     ▼
┌─────────────────────────────────────────────────────────┐
│  bot.py  (FastAPI + python-telegram-bot, webhook)        │
│                                                          │
│  1. Groq LLM classifies intent → "code" / "read" /      │
│     "other"  (llama-3.1-8b-instant, ~50 tokens)         │
│                                                          │
│  2. "read" → fetch file via GitHub REST API              │
│  3. "code" → run_agent_pipeline() in a thread            │
└──────────────────────────┬──────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────┐
│  agents.py  (CrewAI sequential pipeline)                 │
│                                                          │
│  ┌──────────────────────────────────────────────────┐   │
│  │  Planner Agent  (Cerebras gpt-oss-120b)           │   │
│  │  • Searches codebase (Supabase pgvector)          │   │
│  │  • Reads relevant files via GitHub MCP            │   │
│  │  • Outputs a 3-5 bullet implementation plan       │   │
│  └────────────────────┬─────────────────────────────┘   │
│                       │ plan                             │
│  ┌────────────────────▼─────────────────────────────┐   │
│  │  Coder Agent  (Cerebras gpt-oss-120b)             │   │
│  │  • Reads full current file contents               │   │
│  │  • Extends (never rewrites) existing code         │   │
│  │  • Outputs FILE_PATH / CODE_START / CODE_END      │   │
│  └────────────────────┬─────────────────────────────┘   │
│                       │ parsed files                     │
└──────────────────────┬┘─────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────┐
│  github_mcp.py  (GitHub REST API)                        │
│  • Creates branch  agent/<task>-<timestamp>              │
│  • Pushes all changed files in one commit each           │
│  • Opens a single PR → returns PR URL to user            │
└─────────────────────────────────────────────────────────┘
```

### Supporting modules

| File | Responsibility |
|---|---|
| `supabase_mcp.py` | Supabase MCP client — SQL execution, conversation history, agent action log, pgvector embeddings |
| `vector_memory.py` | Repo indexing — reads files via PyGithub, generates embeddings, upserts into Supabase |
| `github_tool.py` | PyGithub wrapper used exclusively by the indexer to walk the repo tree and read file content |
| `embedding.py` | Singleton loader for the `all-MiniLM-L6-v2` sentence-transformer model (~100 MB) |
| `memory.py` | Thin re-export shim — imports from `supabase_mcp` to keep `bot.py` imports clean |

---

## Models & Services

| Component | Model / Service |
|---|---|
| Planning & Coding agents | **Cerebras** `gpt-oss-120b` via CrewAI LLM |
| Intent classification | **Groq** `llama-3.1-8b-instant` |
| Code embeddings | **sentence-transformers** `all-MiniLM-L6-v2` (local) |
| Vector store | **Supabase** pgvector |
| GitHub automation | **GitHub MCP Server** `@modelcontextprotocol/server-github` |
| Database (memory/actions) | **Supabase** (via `@supabase/mcp-server-supabase`) |
| Bot framework | **python-telegram-bot** v22+ |
| Web server | **FastAPI** + **Uvicorn** (webhook mode) |

---

## Prerequisites

- Python 3.11+
- Node.js 18+ (for `npx` — runs the MCP servers)
- A publicly reachable HTTPS URL for the Telegram webhook (e.g. via [ngrok](https://ngrok.com) or a cloud deployment)

### Required accounts / tokens

| Variable | Where to get it |
|---|---|
| `BOT_TOKEN` | [@BotFather](https://t.me/BotFather) on Telegram |
| `GROQ_API_KEY` | [console.groq.com](https://console.groq.com) |
| `CEREBRAS_API_KEY` | [cloud.cerebras.ai](https://cloud.cerebras.ai) |
| `GITHUB_TOKEN` | GitHub → Settings → Developer settings → Personal access tokens (needs `repo` scope) |
| `GITHUB_REPO` | `owner/repo-name` of the repo the bot should code in |
| `SUPABASE_ACCESS_TOKEN` | Supabase → Account → Access tokens |
| `SUPABASE_PROJECT_ID` | Supabase → Project settings → General |

---

## Configuration

Copy the template below into a `.env` file at the project root:

```env
# Telegram
BOT_TOKEN=your_telegram_bot_token
WEBHOOK_URL=https://your-public-domain.com      # no trailing slash
WEBHOOK_SECRET=any_random_secret_string         # optional but recommended

# Security — comma-separated Telegram user IDs allowed to use the bot.
# Leave empty to allow everyone.
ALLOWED_USER_IDS=123456789,987654321

# LLM providers
GROQ_API_KEY=your_groq_api_key
CEREBRAS_API_KEY=your_cerebras_api_key

# GitHub
GITHUB_TOKEN=ghp_...
GITHUB_REPO=owner/repo-name

# Supabase
SUPABASE_ACCESS_TOKEN=sbp_...
SUPABASE_PROJECT_ID=your_project_id
```

### Supabase setup

Run these SQL statements in your Supabase SQL editor to create the required tables:

```sql
-- Enable pgvector
create extension if not exists vector;

-- Conversation history
create table if not exists conversations (
  id          bigserial primary key,
  user_id     bigint not null,
  role        text   not null,
  content     text   not null,
  timestamp   timestamptz default now()
);

-- Agent action log
create table if not exists agent_actions (
  id          bigserial primary key,
  user_id     bigint not null,
  action      text   not null,
  details     jsonb  default '{}'::jsonb,
  timestamp   timestamptz default now()
);

-- Code embeddings for semantic search
create table if not exists embeddings (
  id          bigserial primary key,
  file_path   text   not null unique,
  content     text   not null,
  embedding   vector(384),
  updated_at  timestamptz default now()
);

-- Vector similarity search function
create or replace function match_embeddings(
  query_embedding vector(384),
  match_count     int default 5
)
returns table (file_path text, content text, similarity float)
language sql stable as $$
  select file_path, content,
         1 - (embedding <=> query_embedding) as similarity
  from   embeddings
  order  by embedding <=> query_embedding
  limit  match_count;
$$;
```

---

## Installation

> This project uses [uv](https://docs.astral.sh/uv/) for dependency management.

```bash
# 1. Clone
git clone https://github.com/your-username/telegram-github-connection.git
cd telegram-github-connection

# 2. Install uv (if not already installed)
curl -LsSf https://astral.sh/uv/install.sh | sh

# 3. Install dependencies and create virtual environment
uv sync

# 4. Configure environment
cp .env.example .env   # then fill in your values
```

To add or remove packages, use `uv add <package>` / `uv remove <package>` — this keeps both `pyproject.toml` and `uv.lock` in sync.

---

## Running

```bash
uv run uvicorn bot:app --host 0.0.0.0 --port 8000
```

The server starts and registers the Telegram webhook at `WEBHOOK_URL/webhook` automatically on startup.

**Local development with ngrok:**

```bash
ngrok http 8000
# copy the https:// URL into WEBHOOK_URL in your .env, then restart the server
```

---

## Bot Commands

| Command | Description |
|---|---|
| `/start` | Welcome message and usage guide |
| `/index` | Embed the entire GitHub repo into Supabase for semantic search |
| `/status` | Show how many files are currently indexed |
| `/read <file>` | Read a file from the repo (e.g. `/read src/app.js`) |
| `/clear` | Clear conversation memory for the current user |

Or just type any coding task in plain English — the bot will classify the intent and route it automatically.

---

## Project Structure

```
.
├── bot.py            # FastAPI server, webhook handler, Telegram command/message handlers
├── agents.py         # CrewAI Planner + Coder agents and pipeline orchestration
├── github_mcp.py     # GitHub MCP wrapper + REST API for branch/file/PR operations
├── github_tool.py    # PyGithub wrapper (used by the repo indexer)
├── supabase_mcp.py   # Supabase MCP client: SQL, conversation memory, embeddings
├── vector_memory.py  # Repo indexing: read → embed → upsert into Supabase pgvector
├── embedding.py      # Singleton sentence-transformer model loader
├── memory.py         # Re-export shim for supabase_mcp memory functions
└── pyproject.toml    # Project metadata and dependencies
```

---

## Security

- **User allowlist** — set `ALLOWED_USER_IDS` to restrict access to specific Telegram users. Leave empty to allow everyone.
- **Webhook secret** — set `WEBHOOK_SECRET` to verify requests come from Telegram.
- **Message length cap** — messages over 2000 characters are rejected to control LLM costs.
- **Path validation** — the coder's output is validated to reject paths containing `..` or absolute paths.
- **Minimal MCP subprocess env** — only required secrets are passed to MCP subprocess environments; the full `os.environ` is never forwarded.

---

## References

- [Model Context Protocol (MCP) — Official Docs](https://modelcontextprotocol.io/introduction)
- [CrewAI — Official Docs](https://docs.crewai.com)
- [CrewAI MCP Integration](https://docs.crewai.com/concepts/mcp)
- [uv — Python Package Manager](https://docs.astral.sh/uv/)
