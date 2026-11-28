import os
import json
import time
import sqlite3
from contextlib import contextmanager

import httpx
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.responses import StreamingResponse, FileResponse
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv()

# --- CẤU HÌNH ---
DB_PATH = os.getenv("DB_PATH", "storybox.db")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
# Lấy model mặc định từ env, nếu không có thì dùng bản sonnet mới nhất
MODEL = os.getenv("ANTHROPIC_MODEL", "claude-3-5-sonnet-20241022")
MAX_TOKENS = int(os.getenv("MAX_TOKENS", "1500"))
HISTORY_BUDGET = 20000

SCHEMA = """
CREATE TABLE IF NOT EXISTS stories(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  title TEXT NOT NULL,
  genre TEXT, pov TEXT, tense TEXT, style TEXT,
  created_at REAL
);
CREATE TABLE IF NOT EXISTS messages(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  story_id INTEGER NOT NULL,
  role TEXT NOT NULL,
  content TEXT NOT NULL,
  created_at REAL
);
CREATE INDEX IF NOT EXISTS idx_msg_story ON messages(story_id, id);
"""

@contextmanager
def db():
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()

with db() as c:
    c.executescript(SCHEMA)

app = FastAPI(title="StoryBox")

# --- MODELS ---
class StoryIn(BaseModel):
    title: str = "Truyện không tên"
    genre: str = ""
    pov: str = ""
    tense: str = ""
    style: str = ""

class ChatIn(BaseModel):
    story_id: int
    message: str

# --- PROMPT CHO CLAUDE ---
def build_system_prompt(story: dict) -> str:
    return f"""Bạn là một tiểu thuyết gia chuyên nghiệp, viết bằng tiếng Việt.

HỒ SƠ TRUYỆN
- Tựa đề: {story.get('title') or '(chưa đặt)'}
- Thể loại: {story.get('genre') or 'tự do'}
- Ngôi kể: {story.get('pov') or 'ngôi thứ ba'}
- Thì: {story.get('tense') or 'quá khứ'}
- Văn phong: {story.get('style') or 'giàu hình ảnh'}

QUY TẮC BẮT BUỘC
- Viết tiếp mạch truyện đúng từ điểm dừng của đoạn hội thoại trước.
- Tuyệt đối KHÔNG mở bài, KHÔNG tóm tắt lại, KHÔNG kết luận, KHÔNG giải thích.
- KHÔNG nhắc tới người dùng, KHÔNG hỏi lại, KHÔNG đề nghị giúp đỡ.
- Chi tiết giác quan cụ thể, hành động cụ thể, thoại có cá tính.
- Nếu người dùng đưa chỉ đạo (vd: "chuyển sang cảnh chiến đấu"), hãy viết thẳng cảnh đó, không bình luận.
"""

# --- ROUTES ---
@app.get("/")
def serve_index():
    return FileResponse("index.html")

@app.get("/api/stories")
def list_stories():
    with db() as c:
        rows = c.execute("SELECT id, title, genre FROM stories ORDER BY id DESC").fetchall()
    return [dict(r) for r in rows]

@app.post("/api/stories")
def create_story(s: StoryIn):
    with db() as c:
        cur = c.execute(
            "INSERT INTO stories(title, genre, pov, tense, style, created_at) VALUES(?,?,?,?,?,?)",
            (s.title, s.genre, s.pov, s.tense, s.style, time.time()),
        )
        sid = cur.lastrowid
    return {"id": sid}

@app.get("/api/stories/{sid}")
def get_story(sid: int):
    with db() as c:
        story = c.execute("SELECT * FROM stories WHERE id=?", (sid,)).fetchone()
        if not story:
            raise HTTPException(404, "Không tìm thấy truyện")
        rows = c.execute("SELECT id, role, content FROM messages WHERE story_id=? ORDER BY id", (sid,)).fetchall()
    return {**dict(story), "messages": [dict(r) for r in rows]}

@app.delete("/api/stories/{sid}")
def delete_story(sid: int):
    with db() as c:
        c.execute("DELETE FROM messages WHERE story_id=?", (sid,))
        c.execute("DELETE FROM stories WHERE id=?", (sid,))
    return {"ok": True}

@app.get("/api/stories/{sid}/export")
def export_story(sid: int):
    with db() as c:
        story = c.execute("SELECT * FROM stories WHERE id=?", (sid,)).fetchone()
        rows = c.execute("SELECT role, content FROM messages WHERE story_id=? ORDER BY id", (sid,)).fetchall()
    if not story:
        raise HTTPException(404, "Không tìm thấy truyện")
    parts = [f"# {story['title']}\n"]
    for r in rows:
        if r["role"] == "assistant":
            parts.append(r["content"] + "\n")
    return {"markdown": "\n".join(parts)}

# Hàm gọi Claude API
async def call_claude_stream(system_prompt: str, history: list[dict], user_msg: str):
    # Claude yêu cầu messages phải bắt đầu bằng user và kết thúc bằng user/assistant xen kẽ
    # Lịch sử lấy từ DB đã chuẩn format role user/assistant
    messages = [{"role": m["role"], "content": m["content"]} for m in history]
    messages.append({"role": "user", "content": user_msg})
    
    # Cắt bớt nếu quá dài
    total_len = sum(len(m["content"]) for m in messages)
    while total_len > HISTORY_BUDGET and len(messages) > 2:
        removed = messages.pop(1) # Giữ lại tin đầu tiên
        total_len -= len(removed["content"])

    headers = {
        "x-api-key": ANTHROPIC_API_KEY,
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
        "accept": "text/event-stream"
    }
    
    payload = {
        "model": MODEL,
        "max_tokens": MAX_TOKENS,
        "system": system_prompt,
        "messages": messages,
        "stream": True,
        "temperature": 0.8
    }

    async with httpx.AsyncClient(timeout=None) as client:
        async with client.stream("POST", "https://api.anthropic.com/v1/messages", headers=headers, json=payload) as r:
            if r.status_code != 200:
                err = (await r.aread()).decode()
                raise RuntimeError(f"Lỗi API Anthropic: {err}")
            
            async for line in r.aiter_lines():
                if line.startswith("data: "):
                    data_str = line[6:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        data = json.loads(data_str)
                        if data["type"] == "content_block_delta" and "text" in data.get("delta", {}):
                            yield data["delta"]["text"]
                    except json.JSONDecodeError:
                        continue

@app.post("/api/chat")
async def chat(inp: ChatIn):
    with db() as c:
        story = c.execute("SELECT * FROM stories WHERE id=?", (inp.story_id,)).fetchone()
        if not story:
            raise HTTPException(404, "Không tìm thấy truyện")
        
        # Lấy lịch sử trước
        rows = c.execute("SELECT role, content FROM messages WHERE story_id=? ORDER BY id", (inp.story_id,)).fetchall()
        history = [dict(r) for r in rows]
        
        # Lưu tin nhắn mới của user
        c.execute("INSERT INTO messages(story_id, role, content, created_at) VALUES(?,?,?,?)", (inp.story_id, "user", inp.message, time.time()))

    sys_prompt = build_system_prompt(dict(story))

    async def generate():
        acc = []
        try:
            async for chunk in call_claude_stream(sys_prompt, history, inp.message):
                acc.append(chunk)
                yield f"data: {json.dumps({'delta': chunk}, ensure_ascii=False)}\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'error': str(e)}, ensure_ascii=False)}\n\n"
            return
        
        full_text = "".join(acc).strip()
        if full_text:
            with db() as c:
                c.execute("INSERT INTO messages(story_id, role, content, created_at) VALUES(?,?,?,?)", (inp.story_id, "assistant", full_text, time.time()))
        
        yield f"data: {json.dumps({'done': True})}\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream", headers={"X-Accel-Buffering": "no"})

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=True)
