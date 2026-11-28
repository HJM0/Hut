import json
import os
import uuid
from pathlib import Path

from anthropic import AsyncAnthropic
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "stories.json"

MODEL = os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-5-5")
MAX_TOKENS = int(os.environ.get("MAX_TOKENS", "1500"))
MAX_HISTORY = 40  # số tin nhắn gần nhất gửi lên model

app = FastAPI()

stories: dict[str, dict] = {}
active: set[str] = set()  # truyện đang được sinh nội dung
_client: AsyncAnthropic | None = None


def get_client() -> AsyncAnthropic:
    global _client
    if _client is None:
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise RuntimeError("Chưa đặt biến môi trường ANTHROPIC_API_KEY")
        _client = AsyncAnthropic()
    return _client


def load_stories() -> None:
    if not DATA_FILE.exists():
        return
    try:
        data = json.loads(DATA_FILE.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            stories.update(data)
    except (OSError, json.JSONDecodeError):
        print("Cảnh báo: không đọc được stories.json, bắt đầu với dữ liệu rỗng")


def save_stories() -> None:
    tmp = DATA_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(stories, ensure_ascii=False), encoding="utf-8")
    tmp.replace(DATA_FILE)


load_stories()


class StoryIn(BaseModel):
    title: str = Field("Truyện không tên", max_length=200)
    genre: str = Field("", max_length=200)
    pov: str = Field("", max_length=100)
    tense: str = Field("", max_length=100)
    style: str = Field("", max_length=300)
    language: str = Field("tiếng Việt", max_length=50)


class ChatIn(BaseModel):
    story_id: str = Field(max_length=64)
    message: str = Field(min_length=1, max_length=8000)


def build_system_prompt(s: dict) -> str:
    return (
        "Bạn là cộng sự viết truyện. "
        f"Thể loại: {s['genre']}. Ngôi kể: {s['pov']}. Thì: {s['tense']}. "
        f"Văn phong: {s['style']}. Ngôn ngữ: {s['language']}. "
        "Khi người dùng đưa ý tưởng hoặc hướng đi, hãy viết tiếp truyện thành văn xuôi, "
        "giữ nhất quán nhân vật, bối cảnh, mạch truyện và giọng văn đã có. "
        "Chỉ viết phần truyện, không thêm lời giải thích, trừ khi người dùng hỏi trực tiếp."
    )


def history_window(messages: list[dict]) -> list[dict]:
    start = max(0, len(messages) - MAX_HISTORY)
    start += start % 2  # tin nhắn của user nằm ở chỉ số chẵn; luôn bắt đầu bằng user
    return messages[start:]


def sse(obj: dict) -> str:
    return "data: " + json.dumps(obj, ensure_ascii=False) + "\n\n"


@app.get("/")
async def index():
    return FileResponse(BASE_DIR / "index.html")


@app.post("/api/stories")
async def create_story(body: StoryIn):
    story_id = uuid.uuid4().hex
    stories[story_id] = {
        "id": story_id,
        "title": body.title,
        "genre": body.genre,
        "pov": body.pov,
        "tense": body.tense,
        "style": body.style,
        "language": body.language,
        "messages": [],
    }
    save_stories()
    return {"id": story_id}


@app.post("/api/chat")
async def chat(body: ChatIn):
    story = stories.get(body.story_id)
    if story is None:
        raise HTTPException(status_code=404, detail="Không tìm thấy truyện")
    if body.story_id in active:
        raise HTTPException(status_code=409, detail="Truyện này đang được viết, chờ xong rồi gửi tiếp")

    active.add(body.story_id)
    story["messages"].append({"role": "user", "content": body.message})
    system = build_system_prompt(story)

    async def event_stream():
        done = False
        parts: list[str] = []
        try:
            async with get_client().messages.stream(
                model=MODEL,
                max_tokens=MAX_TOKENS,
                system=system,
                messages=history_window(story["messages"]),
            ) as stream:
                async for text in stream.text_stream:
                    parts.append(text)
                    yield sse({"delta": text})
            reply = "".join(parts)
            if reply:
                story["messages"].append({"role": "assistant", "content": reply})
                save_stories()
                done = True
        except Exception as e:  # noqa: BLE001 - báo lỗi về cho giao diện
            yield sse({"error": f"{type(e).__name__}: {e}"})
        finally:
            if not done:
                story["messages"].pop()  # bỏ tin nhắn user chưa có phản hồi
            active.discard(body.story_id)

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
