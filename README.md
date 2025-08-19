Multi-Agent Chatbot (LangChain + Gradio)

Model: gpt-oss-20b (Demo purpose)

Features
- Multi-session chat with a left sidebar to create, select, and delete chats
- Per-session agent collaboration (each agent has a distinct system prompt)
- File upload parsing (txt, md, csv, json, pdf, docx) and contextual answering

Prerequisites
- Python 3.10+
- An OpenAI API key in the environment variable OPENAI_API_KEY

Setup
```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run
```bash
export HF_TOKEN=sk-...  # put your key here
# print real-time CLI feedback for each user message while Gradio runs
export REALTIME_CLI_FEEDBACK=1
python app.py
```

Tests
```bash
pip install -r requirements.txt  # includes pytest
pytest -q
```

Config
- Timeout: set `OPENAI_TIMEOUT` seconds (default: `30`).
- Retries: set `OPENAI_MAX_RETRIES` (default: `2`).
- Server port: set `PORT` (default: `7860`).
- Server host: set `SERVER_NAME` (e.g., `0.0.0.0` to expose externally).

Usage
- Pick "Agent for New Chat" and click "New Chat" to create a session.
- Use the left "Chats" list to switch sessions; use "Delete Selected Chat" to remove one.
- Upload files to inject context; the assistant will utilize it when relevant.
- Type your message and press "Send".
 - If `REALTIME_CLI_FEEDBACK=1` is set, you'll see a background-printed feedback block in the terminal for each message.
 - The UI shows an "Orchestration" panel that dynamically indicates: routing (Coordinator), which agent runs, and when aggregation completes.

Add/Customize Agents
- Edit the `AGENTS` dict in `backend/app.py` to add or tweak system prompts.
