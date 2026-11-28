# Hut (StoryBox)

Giao diện chat viết truyện (`index.html`) và backend (`server.py`) gọi Claude qua Anthropic API.

## Chạy

```
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
set ANTHROPIC_API_KEY=sk-ant-...   # PowerShell: $env:ANTHROPIC_API_KEY="sk-ant-..."
uvicorn server:app --port 8000
```

Mở http://localhost:8000

Biến tùy chọn: `ANTHROPIC_MODEL` (mặc định `claude-sonnet-5-5`), `MAX_TOKENS` (mặc định 1500).

Lưu ý: GitHub Pages chỉ chạy file tĩnh nên không chạy được backend này; hãy chạy local hoặc deploy `server.py` lên một host Python.
