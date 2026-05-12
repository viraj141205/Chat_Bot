# MediTab AI Chatbot

A modern, autonomous AI assistant powered by local large language models (Ollama + LLaMA 3) and LangChain. Built with a lightning-fast FastAPI backend and a sleek, glassmorphic frontend UI.

## Features
- **Local AI Inference**: 100% private and offline using Ollama and the LLaMA 3 model.
- **Autonomous Tool Use**: The agent intelligently decides when to use built-in tools (Calculator, DateTime, WordCounter) using the Zero-Shot ReAct framework.
- **Conversational Memory**: Maintains context using rolling window memory buffers, preventing context overflow while staying perfectly relevant.
- **Dynamic Question Suggestions**: Automatically generates highly contextual follow-up questions after every response to guide the conversation.
- **Modern UI**: A standalone, zero-framework, glassmorphic frontend featuring smooth gradients and responsive animations.

## Folder Structure

```text
ai-chatbot/
├── backend/
│   ├── .env                 # Environment variables (excluded from git)
│   ├── main.py              # FastAPI server logic, API endpoints, LangChain agents
│   ├── requirements.txt     # Python dependencies
│   └── venv/                # Virtual environment (excluded from git)
├── frontend/
│   └── index.html           # Single-page HTML/JS/CSS application
├── .gitignore               # Git ignore rules
└── README.md                # Project documentation
```

## Installation

### 1. Install Prerequisites
- **Python 3.10+**
- **Ollama**: Download and install from [ollama.com](https://ollama.com/)

### 2. Setup Ollama & LLaMA 3
Before starting the backend, you must pull the model:
```bash
ollama pull llama3
ollama serve
```

### 3. Setup the Backend
Navigate to the `backend` folder and set up the virtual environment:

**Windows (PowerShell):**
```powershell
cd backend
python -m venv venv
.\venv\Scripts\Activate
pip install -r requirements.txt
```

**macOS/Linux:**
```bash
cd backend
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

*(Optional)* Create a `.env` file in the `backend` directory referencing the provided template in the code, adjusting variables if necessary.

## Running the Application

### Backend
From the `backend` folder, with your virtual environment active, run the Uvicorn server:
```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```
The API will be available at `http://localhost:8000`. You can access the interactive Swagger documentation at `http://localhost:8000/docs`.

### Frontend
Because the frontend is a plain HTML file, no build step or node server is required! 
Simply double-click `frontend/index.html` to open it in your web browser.

## API Documentation

### `GET /health`
Verifies server status and checks if Ollama is actively reachable.
**Response:**
```json
{
  "status": "ok",
  "model": "llama3",
  "ollama_url": "http://localhost:11434",
  "ollama_online": true
}
```

### `POST /chat-with-tools`
The primary endpoint for interacting with the autonomous agent.
**Request:**
```json
{
  "message": "What is 15 * 8?",
  "session_id": "session_abc123"
}
```
**Response:**
```json
{
  "reply": "15 multiplied by 8 is 120.",
  "session_id": "session_abc123"
}
```

### `POST /suggest-questions`
Generates context-aware follow-up questions.
**Request:**
```json
{
  "last_message": "15 multiplied by 8 is 120."
}
```
**Response:**
```json
{
  "questions": [
    "Can you calculate 120 divided by 5?",
    "What is the square root of 120?",
    "Are there other math functions you can perform?"
  ]
}
```

### `GET /starter-questions`
Returns hardcoded questions for new users.
**Response:**
```json
{
  "questions": [
    "What capabilities do you have?",
    "Can you help me calculate something?"
  ]
}
```

### `POST /reset`
Clears the conversation memory for a specific session.
**Request:**
```json
{
  "session_id": "session_abc123"
}
```

## Memory System & Prompting Strategy

- **Memory**: The app uses LangChain's `ConversationBufferWindowMemory` with a size of `k=10`. This means it strictly remembers the last 10 human-AI interactions. This acts as a rolling window, keeping Ollama's context size well within bounds to guarantee fast inference times and prevent out-of-memory errors.
- **Agent Prompting**: The app relies on the `ZERO_SHOT_REACT_DESCRIPTION` paradigm. The system prompt forces the AI to execute a "Thought -> Action -> Observation" loop. By injecting the tool names and descriptions directly into the prompt, the LLaMA 3 model is empowered to autonomously decide *when* to execute a mathematical calculation versus *when* to check the system clock, ensuring highly accurate responses that bypass inherent LLM reasoning limitations.

## Limitations & Future Improvements
1. **Agent Parsing Fragility**: Because smaller local models like LLaMA 3 8B occasionally ignore strict prompt formatting, the ReAct parsing loop may occasionally fail. 
   * **Fix**: Upgrade the backend to use `LangGraph` or LangChain's newer `create_tool_calling_agent` which utilizes native JSON-schema tool calling for perfect reliability.
2. **Session Persistence**: Currently, memory is stored in a Python dictionary. If the FastAPI server restarts, all chat histories are wiped.
   * **Fix**: Implement Redis or PostgreSQL backed memory (`RedisChatMessageHistory` or `SQLChatMessageHistory`).
3. **No Streaming Support**: The frontend hangs while the agent executes its thought loop.
   * **Fix**: Convert the endpoints to yield `Server-Sent Events (SSE)` or use WebSockets, allowing the UI to stream thoughts and partial words in real-time.
