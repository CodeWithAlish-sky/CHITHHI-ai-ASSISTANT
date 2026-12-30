"""Long-term memory in a small SQLite database."""
import json
import sqlite3
from contextlib import contextmanager

from .config import data_dir


@contextmanager
def db():
    conn = sqlite3.connect(data_dir() / "assistant.db")
    try:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS messages(id INTEGER PRIMARY KEY, role TEXT, content TEXT);
            CREATE TABLE IF NOT EXISTS notes(text TEXT UNIQUE);
            CREATE TABLE IF NOT EXISTS tasks(text TEXT UNIQUE, done INTEGER DEFAULT 0);
            CREATE TABLE IF NOT EXISTS chunks(source TEXT, text TEXT, embedding TEXT);
            CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY, value TEXT);
            CREATE TABLE IF NOT EXISTS feedback(answer TEXT, liked INTEGER);
        """)
        if "chat" not in [r[1] for r in conn.execute("PRAGMA table_info(messages)")]:
            conn.execute("ALTER TABLE messages ADD COLUMN chat TEXT DEFAULT 'Main'")
        with conn:  # commits on success
            yield conn
    finally:
        conn.close()


def add_message(role: str, content: str, chat: str = "Main") -> None:
    with db() as c:
        c.execute("INSERT INTO messages(role, content, chat) VALUES (?, ?, ?)", (role, content, chat))


def history(limit: int = 10, chat: str = "Main") -> list[dict]:
    with db() as c:
        rows = c.execute("SELECT role, content FROM messages WHERE chat = ? ORDER BY id DESC LIMIT ?",
                         (chat, limit)).fetchall()
    return [{"role": r, "content": t} for r, t in reversed(rows)]


def chats() -> list[str]:
    with db() as c:
        names = [r[0] for r in c.execute("SELECT DISTINCT chat FROM messages")]
    return ["Main", *sorted(n for n in names if n != "Main")]


def clear_chat(chat: str = "Main") -> None:
    with db() as c:
        c.execute("DELETE FROM messages WHERE chat = ?", (chat,))


def save_note(text: str) -> None:
    with db() as c:
        c.execute("INSERT OR IGNORE INTO notes(text) VALUES (?)", (text,))


def all_notes() -> list[str]:
    with db() as c:
        return [row[0] for row in c.execute("SELECT text FROM notes")]


def add_task(text: str) -> None:
    with db() as c:
        c.execute("INSERT OR REPLACE INTO tasks(text, done) VALUES (?, 0)", (text,))


def open_tasks() -> list[str]:
    with db() as c:
        return [row[0] for row in c.execute("SELECT text FROM tasks WHERE done = 0")]


def finish_task(text: str) -> bool:
    with db() as c:
        return c.execute("UPDATE tasks SET done = 1 WHERE text = ?", (text,)).rowcount > 0


def get_setting(key: str, default: str = "") -> str:
    with db() as c:
        row = c.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
    return row[0] if row else default


def set_setting(key: str, value: str) -> None:
    with db() as c:
        c.execute("INSERT OR REPLACE INTO settings VALUES (?, ?)", (key, value))


def add_feedback(answer: str, liked: bool) -> None:
    with db() as c:
        c.execute("INSERT INTO feedback VALUES (?, ?)", (answer, int(liked)))


def erase_everything() -> None:
    """Delete chats, notes, tasks, documents, profile and feedback."""
    with db() as c:
        c.execute("PRAGMA secure_delete = ON")
        for table in ("messages", "notes", "tasks", "chunks", "settings", "feedback"):
            c.execute(f"DELETE FROM {table}")


def backup() -> str:
    with db() as c:
        data = {t: c.execute(f"SELECT * FROM {t}").fetchall()
                for t in ("messages", "notes", "tasks", "chunks", "settings", "feedback")}
    return json.dumps(data, ensure_ascii=False)


def restore(text: str) -> None:
    """Replace all data with a backup. Nothing changes if the file is wrong."""
    data = json.loads(text)
    with db() as c:
        for table in ("messages", "notes", "tasks", "chunks", "settings", "feedback"):
            c.execute(f"DELETE FROM {table}")
            for row in data[table]:
                marks = ",".join("?" * len(row))
                c.execute(f"INSERT INTO {table} VALUES ({marks})", row)
