import asyncio
import json
import os
import threading
import time

from dotenv import load_dotenv
from flask import Flask, send_file
from openai import OpenAI
from telegram import Update
from telegram.ext import (
    ApplicationBuilder,
    ContextTypes,
    MessageHandler,
    filters,
)


# =========================================================
# 1. LOAD SETTINGS FROM .env
# =========================================================

load_dotenv()

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
AIPIPE_TOKEN = os.getenv("AIPIPE_TOKEN")
LOG_URL = os.getenv(
    "LOG_URL",
    "http://127.0.0.1:8000/run.jsonl",
)

if not TELEGRAM_BOT_TOKEN:
    raise ValueError(
        "TELEGRAM_BOT_TOKEN is missing from the .env file."
    )

if not AIPIPE_TOKEN:
    raise ValueError(
        "AIPIPE_TOKEN is missing from the .env file."
    )


# =========================================================
# 2. OPENAI / AIPIPE CLIENT
# =========================================================

client = OpenAI(
    base_url="https://aipipe.org/openai/v1",
    api_key=AIPIPE_TOKEN,
)


# =========================================================
# 3. LOG FILE AND CONVERSATION HISTORY
# =========================================================

LOG_FILE = "run.jsonl"

# Stores recent messages separately for each Telegram chat.
conversation_history: dict[int, list[dict[str, str]]] = {}


def ensure_log_file() -> None:
    """Create run.jsonl when it does not exist."""

    if not os.path.exists(LOG_FILE):
        with open(LOG_FILE, "w", encoding="utf-8"):
            pass


def log_event(event: dict) -> None:
    """Write one event as one JSON line."""

    ensure_log_file()

    event["timestamp"] = time.time()

    with open(LOG_FILE, "a", encoding="utf-8") as file:
        file.write(
            json.dumps(
                event,
                ensure_ascii=False,
            )
            + "\n"
        )


# =========================================================
# 4. CALL THE AI MODEL
# =========================================================

def ask_ai(history: list[dict[str, str]]) -> str:
    """Send recent conversation messages to the AI."""

    system_prompt = """
You are a careful data analyst.

Answer the user's LAST message. Earlier messages may be used only as
context.

The user's last message will normally specify an exact JSON response
shape.

Important rules:

1. Return only one valid raw JSON object.
2. Do not use Markdown.
3. Do not use code fences.
4. Do not write explanations before or after the JSON.
5. Do not add unnecessary keys.
6. Preserve the exact key names and nesting requested by the user.
7. Calculate numerical answers carefully.
8. Use valid JSON types: strings, numbers, objects, arrays, booleans,
   or null.
9. When the requested JSON contains log_url, include a log_url field.
"""

    response = client.chat.completions.create(
        model="gpt-5-mini",
        messages=[
            {
                "role": "system",
                "content": system_prompt,
            },
            *history[-6:],
        ],
    )

    content = response.choices[0].message.content

    if content is None:
        raise ValueError("The AI returned an empty response.")

    return content.strip()


# =========================================================
# 5. EXTRACT VALID JSON
# =========================================================

def extract_json(reply_text: str) -> dict:
    """Convert the AI response into a Python dictionary."""

    try:
        parsed = json.loads(reply_text)

    except json.JSONDecodeError:
        # Try extracting the first complete-looking JSON object.
        start = reply_text.find("{")
        end = reply_text.rfind("}")

        if start == -1 or end == -1 or end <= start:
            raise ValueError(
                "The AI response did not contain a valid JSON object."
            )

        parsed = json.loads(
            reply_text[start : end + 1]
        )

    if not isinstance(parsed, dict):
        raise ValueError(
            "The AI response must be a JSON object."
        )

    return parsed


# =========================================================
# 6. TELEGRAM MESSAGE HANDLER
# =========================================================

async def handle_message(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
) -> None:
    """Handle each incoming Telegram text message."""

    if update.message is None:
        return

    if update.message.text is None:
        return

    if update.effective_chat is None:
        return

    chat_id = update.effective_chat.id
    user_text = update.message.text.strip()

    print(f"Incoming message: {user_text}")

    log_event(
        {
            "type": "incoming",
            "chat_id": chat_id,
            "text": user_text,
        }
    )

    history = conversation_history.setdefault(
        chat_id,
        [],
    )

    history.append(
        {
            "role": "user",
            "content": user_text,
        }
    )

    try:
        # OpenAI requests are synchronous, so run them in
        # another thread to avoid blocking the Telegram bot.
        reply_text = await asyncio.to_thread(
            ask_ai,
            history,
        )

        parsed = extract_json(reply_text)

        # Add or replace log_url only when the user's requested
        # response appears to require it.
        if (
            "log_url" in parsed
            or "log_url" in user_text.lower()
        ):
            parsed["log_url"] = LOG_URL

        final_reply = json.dumps(
            parsed,
            ensure_ascii=False,
            separators=(",", ":"),
        )

        history.append(
            {
                "role": "assistant",
                "content": final_reply,
            }
        )

        # Keep only the most recent messages.
        conversation_history[chat_id] = history[-8:]

        log_event(
            {
                "type": "outgoing",
                "chat_id": chat_id,
                "text": final_reply,
            }
        )

        print(f"Outgoing reply: {final_reply}")

        await update.message.reply_text(
            final_reply
        )

    except Exception as error:
        print(f"Error: {error}")

        log_event(
            {
                "type": "error",
                "chat_id": chat_id,
                "error": str(error),
            }
        )

        # This is used only when processing fails.
        error_reply = json.dumps(
            {
                "error": "Unable to process the request",
                "log_url": LOG_URL,
            },
            separators=(",", ":"),
        )

        await update.message.reply_text(
            error_reply
        )


# =========================================================
# 7. SMALL WEB SERVER FOR run.jsonl
# =========================================================

web_app = Flask(__name__)


@web_app.get("/")
def home():
    """Health-check page."""

    return {
        "status": "running",
        "message": "Telegram data analyst bot is online",
    }


@web_app.get("/run.jsonl")
def serve_log():
    """Allow the grader to download run.jsonl."""

    ensure_log_file()

    return send_file(
        os.path.abspath(LOG_FILE),
        mimetype="application/jsonl",
        as_attachment=False,
    )


def run_web_server() -> None:
    """Run the Flask server in a separate thread."""

    port = int(
        os.getenv(
            "PORT",
            "8000",
        )
    )

    web_app.run(
        host="0.0.0.0",
        port=port,
        use_reloader=False,
    )


# =========================================================
# 8. START TELEGRAM BOT
# =========================================================

def main() -> None:
    ensure_log_file()

    # Start the web server in the background.
    web_thread = threading.Thread(
        target=run_web_server,
        daemon=True,
    )

    web_thread.start()

    # Create Telegram application.
    telegram_app = (
        ApplicationBuilder()
        .token(TELEGRAM_BOT_TOKEN)
        .build()
    )

    telegram_app.add_handler(
        MessageHandler(
            filters.TEXT & ~filters.COMMAND,
            handle_message,
        )
    )

    print("Telegram bot is running.")
    print("Press Ctrl+C to stop.")
    print(f"Log URL: {LOG_URL}")

    telegram_app.run_polling()


if __name__ == "__main__":
    main()