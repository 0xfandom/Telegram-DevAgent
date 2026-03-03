# ── MUST be first ─────────────────────────────────────────────
import os
os.environ["CREWAI_DISABLE_TELEMETRY"] = "true"
os.environ["OTEL_SDK_DISABLED"] = "true"
os.environ["CREWAI_TELEMETRY_OPT_OUT"] = "true"

import asyncio
import logging
from contextlib import asynccontextmanager
from dotenv import load_dotenv

from fastapi import FastAPI, Request, Response, BackgroundTasks
from telegram import Update
from telegram.ext import Application, CommandHandler, MessageHandler, filters, ContextTypes

from vector_memory import index_repo, get_index_status, update_file_in_index
from agents import run_agent_pipeline
from memory import (
    init_db, save_message, clear_history, save_action,
    get_conversation_history, get_memory_summary
)

load_dotenv()

# ── Configuration ─────────────────────────────────────────────

BOT_TOKEN = os.getenv("BOT_TOKEN")
WEBHOOK_URL = os.getenv("WEBHOOK_URL")
WEBHOOK_SECRET = os.getenv("WEBHOOK_SECRET", "")

# Security: only these Telegram user IDs can use the bot.
# Set ALLOWED_USER_IDS="123,456,789" in .env (comma-separated).
_raw_ids = os.getenv("ALLOWED_USER_IDS", "")
ALLOWED_USER_IDS: set[int] = (
    {int(uid.strip()) for uid in _raw_ids.split(",") if uid.strip()}
    if _raw_ids else set()
)

MAX_MESSAGE_LENGTH = 2000  # reject overly long messages to control LLM costs

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("bot")


# ── Env var validation ────────────────────────────────────────

REQUIRED_ENV_VARS = [
    "BOT_TOKEN", "WEBHOOK_URL", "GROQ_API_KEY",
    "GITHUB_TOKEN", "GITHUB_REPO",
    "SUPABASE_ACCESS_TOKEN", "SUPABASE_PROJECT_ID",
    "CEREBRAS_API_KEY",
]


def validate_env() -> None:
    """Check all required env vars are set. Raises on failure."""
    missing = [v for v in REQUIRED_ENV_VARS if not os.getenv(v)]
    if missing:
        raise RuntimeError(
            f"Missing required environment variables: {', '.join(missing)}. "
            "Check your .env file."
        )


def is_user_allowed(user_id: int) -> bool:
    """Return True if user is in allowlist (or allowlist is empty = open access)."""
    if not ALLOWED_USER_IDS:
        return True  # no allowlist configured = allow everyone
    return user_id in ALLOWED_USER_IDS


# ── LLM Intent Detection ─────────────────────────────────────

import httpx, json as _json

async def classify_intent(message: str) -> dict:
    """
    Use LLM to classify intent. Returns:
    { "intent": "code" | "read" | "other", "file": "script.js" | null }
    """
    prompt = f"""You are an intent classifier for a GitHub coding bot.

User message: "{message}"

Classify the intent and respond with ONLY valid JSON, no explanation:
- "code"  → user wants to add/fix/modify/build something in the codebase
- "read"  → user wants to view/read/see a file or its contents
- "other" → anything else (questions, greetings, etc.)

Also extract the filename if mentioned (e.g. script.js, index.html, style.css).
If no specific file mentioned for read, guess the most likely one from: script.js, index.html, style.css.

Respond ONLY with JSON like:
{{"intent": "code", "file": null}}
{{"intent": "read", "file": "style.css"}}
{{"intent": "other", "file": null}}"""

    try:
        async with httpx.AsyncClient(timeout=10) as client:
            resp = await client.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {os.getenv('GROQ_API_KEY')}",
                    "Content-Type": "application/json"
                },
                json={
                    "model": "llama-3.1-8b-instant",
                    "max_tokens": 50,
                    "temperature": 0,
                    "messages": [{"role": "user", "content": prompt}]
                }
            )
        raw = resp.json()["choices"][0]["message"]["content"].strip()
        raw = raw.replace("```json", "").replace("```", "").strip()
        return _json.loads(raw)
    except Exception as e:
        logger.warning("Intent classification failed: %s — defaulting to 'other'", e)
        return {"intent": "other", "file": None}


# ── Handlers ──────────────────────────────────────────────────

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "Hey! I'm your Dev Agent 🤖\n\n"
        "Send me a coding task like:\n"
        "  • 'Add a high score system to the dino game'\n"
        "  • 'Fix the collision detection bug'\n"
        "  • 'Add a restart button'\n\n"
        "Commands:\n"
        "/index — Index your repo\n"
        "/status — Check index status\n"
        "/clear — Reset memory\n"
        "/read <file> — Read a file (e.g. /read script.js)"
    )


async def error_handler(update, context):
    logger.error("Unhandled error: %s", context.error, exc_info=context.error)


processing_messages: set[int] = set()


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    message_id = update.message.message_id

    if message_id in processing_messages:
        logger.debug("Skipping duplicate message %d", message_id)
        return
    processing_messages.add(message_id)

    try:
        user_message = update.message.text
        user_id = update.message.from_user.id
        user_name = update.message.from_user.first_name

        # ── Security: user allowlist ──
        if not is_user_allowed(user_id):
            logger.warning("Unauthorized user %s (%d) blocked", user_name, user_id)
            await update.message.reply_text("⛔ You are not authorized to use this bot.")
            return

        if not user_message or len(user_message.strip()) < 5:
            await update.message.reply_text(
                "❓ Please send a proper task description!\n\n"
                "Commands: /start /clear /index /status /read"
            )
            return

        # ── Input length cap ──
        if len(user_message) > MAX_MESSAGE_LENGTH:
            await update.message.reply_text(
                f"⚠️ Message too long ({len(user_message)} chars). "
                f"Max is {MAX_MESSAGE_LENGTH} characters."
            )
            return

        logger.info("Message from %s (%d): %s", user_name, user_id, user_message[:100])
        save_message(user_id, "user", user_message)

        # ── LLM classifies intent ──
        intent_result = await classify_intent(user_message)
        intent = intent_result.get("intent", "code")
        filename = intent_result.get("file")
        print(f"🧠 Intent: {intent}, File: {filename}")

        if intent == "read":
            # Normalize fuzzy filenames from LLM (e.g. "css file" -> "style.css")
            FILE_MAP = {
                "css": "style.css", "style": "style.css", "styles": "style.css",
                "js": "script.js", "javascript": "script.js", "script": "script.js",
                "html": "index.html", "index": "index.html",
            }
            if filename:
                clean = filename.lower().strip()
                # if LLM returned a fuzzy name, map it to real filename
                for key, real in FILE_MAP.items():
                    if clean == key or clean.startswith(key + " "):
                        filename = real
                        break
            else:
                filename = "script.js"  # default fallback

            owner = os.getenv("GITHUB_REPO", "/").split("/")[0]
            repo = os.getenv("GITHUB_REPO", "/").split("/")[1]
            await update.message.reply_text(f"📄 Reading {filename}...")
            try:
                # Use REST API directly — avoids MCP threading conflicts with async
                import httpx, base64
                async with httpx.AsyncClient(timeout=15) as client:
                    resp = await client.get(
                        f"https://api.github.com/repos/{owner}/{repo}/contents/{filename}",
                        headers={
                            "Authorization": f"token {os.getenv('GITHUB_TOKEN')}",
                            "Accept": "application/vnd.github.v3+json"
                        }
                    )
                data = resp.json()
                if "content" in data:
                    file_content = base64.b64decode(data["content"]).decode("utf-8")
                    if len(file_content) > 3800:
                        file_content = file_content[:3800] + "\n...(truncated)"
                    await update.message.reply_text(f"📄 `{filename}`:\n\n```\n{file_content}\n```", parse_mode="Markdown")
                else:
                    await update.message.reply_text(f"❌ File not found: {filename}")
            except Exception as e:
                await update.message.reply_text(f"❌ Could not read {filename}: {e}")
            return

        elif intent == "other":
            await update.message.reply_text(
                "ℹ️ I'm a coding agent! I can:\n\n"
                "  🔧 Code — 'add a high score system'\n"
                "  📄 Read — 'show me the css file'\n"
                "  📚 Index repo — /index\n"
                "  📊 Status — /status"
            )
            return


        await context.bot.send_chat_action(
            chat_id=update.effective_chat.id, action="typing"
        )
        await update.message.reply_text(
            "🤖 Running multi-agent pipeline...\n"
            "  1️⃣ Planner analyzing your task\n"
            "  2️⃣ Coder writing the code\n"
            "  3️⃣ Pushing to GitHub via REST API\n"
            "This takes ~60 seconds..."
        )

        # Run blocking pipeline in a thread to avoid freezing the event loop
        pipeline_result = await asyncio.to_thread(
            run_agent_pipeline,
            user_task=user_message,
            user_id=str(user_id),
        )

        pr_url = pipeline_result.get("pr_url", "")

        if pr_url:
            reply = f"🎉 Done!\n\n🔗 {pr_url}"
            # Log the action for agent memory
            save_action(str(user_id), "pr_created", {
                "task": user_message,
                "pr_url": pr_url,
                "branch": pipeline_result.get("branch", ""),
            })
        else:
            reply = (
                "✅ Pipeline complete!\n\n"
                "Check GitHub for your PR.\n\n"
                f"Details:\n{pipeline_result['raw'][-500:]}"
            )

        save_message(user_id, "assistant", reply)
        await update.message.reply_text(reply)

    except Exception as e:
        logger.error("Pipeline error for user %d: %s", user_id, e, exc_info=True)
        await update.message.reply_text(
            f"❌ Something went wrong: {str(e)[:200]}"
        )
    finally:
        processing_messages.discard(message_id)


async def clear_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_id = update.message.from_user.id
    clear_history(user_id)
    await update.message.reply_text("🧹 Memory cleared! Starting fresh.")


async def index_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "📚 Indexing your repo into Supabase...\nThis may take a minute!"
    )
    try:
        result = index_repo()
        await update.message.reply_text(
            f"✅ Repo indexed!\n\n"
            f"📄 Files indexed: {result['indexed']}\n"
            f"⏭️ Files skipped: {result['skipped']}\n\n"
            f"Your agent now deeply understands your codebase!"
        )
    except Exception as e:
        await update.message.reply_text(f"❌ Indexing failed: {e}")


async def status_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    status = get_index_status()
    await update.message.reply_text(
        f"📊 Supabase Vector DB Status:\n"
        f"📄 Files indexed: {status['total_files_indexed']}"
    )


async def read_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Read a file from the repo: /read script.js"""
    from github_mcp import run_github_tool
    import os

    args = update.message.text.replace("/read", "").strip()
    if not args:
        await update.message.reply_text(
            "Usage: /read <file_path>\nExample: /read script.js"
        )
        return

    owner = os.getenv("GITHUB_REPO", "/").split("/")[0]
    repo = os.getenv("GITHUB_REPO", "/").split("/")[1]

    await update.message.reply_text(f"📄 Reading {args}...")
    try:
        result = run_github_tool("get_file_contents", {
            "owner": owner,
            "repo": repo,
            "path": args
        })
        import json
        data = json.loads(result)
        content = data.get("content", result)
        # truncate to Telegram's 4096 char limit
        if len(content) > 3800:
            content = content[:3800] + "\n\n...(truncated)"
        await update.message.reply_text(f"📄 `{args}`:\n\n{content}", parse_mode="Markdown")
    except Exception as e:
        await update.message.reply_text(f"❌ Could not read file: {e}")


async def unknown_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "❓ Unknown command.\n\n"
        "Available commands:\n"
        "/start — Welcome message\n"
        "/clear — Reset memory\n"
        "/index — Index repo into Supabase\n"
        "/status — Check index status\n"
        "/read <file> — Read a file from repo\n\n"
        "Or just send me a coding task!"
    )


# ── App Setup ─────────────────────────────────────────────────

ptb_app = Application.builder().token(BOT_TOKEN).build()
ptb_app.add_handler(CommandHandler("start", start))
ptb_app.add_handler(CommandHandler("clear", clear_command))
ptb_app.add_handler(CommandHandler("index", index_command))
ptb_app.add_handler(CommandHandler("status", status_command))
ptb_app.add_handler(CommandHandler("read", read_command))
ptb_app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))
ptb_app.add_error_handler(error_handler)
ptb_app.add_handler(MessageHandler(filters.COMMAND, unknown_command))


@asynccontextmanager
async def lifespan(app: FastAPI):
    validate_env()
    init_db()
    webhook_kwargs: dict = {
        "url": f"{WEBHOOK_URL}/webhook",
        "allowed_updates": ["message"],
        "drop_pending_updates": True,
    }
    if WEBHOOK_SECRET:
        webhook_kwargs["secret_token"] = WEBHOOK_SECRET
    await ptb_app.bot.set_webhook(**webhook_kwargs)
    await ptb_app.initialize()
    await ptb_app.start()
    logger.info("Webhook set to %s/webhook", WEBHOOK_URL)
    if ALLOWED_USER_IDS:
        logger.info("User allowlist active: %s", ALLOWED_USER_IDS)
    else:
        logger.warning("No ALLOWED_USER_IDS set — bot is open to ALL users")
    yield
    await ptb_app.bot.delete_webhook()
    await ptb_app.stop()
    await ptb_app.shutdown()
    logger.info("Bot stopped")


app = FastAPI(lifespan=lifespan)


@app.get("/")
async def root():
    return {"status": "Bot is running"}


@app.post("/webhook")
async def webhook(request: Request, background_tasks: BackgroundTasks):
    # Verify Telegram webhook secret if configured
    if WEBHOOK_SECRET:
        token = request.headers.get("X-Telegram-Bot-Api-Secret-Token", "")
        if token != WEBHOOK_SECRET:
            logger.warning("Webhook request with invalid secret token")
            return Response(status_code=403)

    data = await request.json()
    if "update_id" not in data:
        return Response(status_code=200)
    update = Update.de_json(data=data, bot=ptb_app.bot)
    background_tasks.add_task(ptb_app.process_update, update)
    return Response(status_code=200)