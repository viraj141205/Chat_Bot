# 🤖 AI Chatbot — Complete Setup Guide

## ✅ System Check Results (Your Machine)

| Tool | Version | Status |
|------|---------|--------|
| Python | 3.13.1 | ✅ Ready (3.10+ required) |
| Node.js | v22.12.0 | ✅ Ready (18+ required) |
| npm | 10.9.0 | ✅ Ready |
| Ollama | — | ⬇️ Needs Installation |

---

## 1. Install Ollama

Ollama runs LLMs (like Llama 3) locally on your machine with no cloud costs.

### Windows
1. Go to **https://ollama.com/download**
2. Download the Windows installer (`.exe`) and run it
3. After install, open a new PowerShell or Command Prompt and run:

```powershell
ollama pull llama3      # Downloads ~4.7 GB model
ollama serve            # Starts API on http://localhost:11434
```

> **Tip**: Ollama automatically starts in the background on Windows after install. Check the system tray.

### macOS
```bash
brew install ollama
# OR download the app from https://ollama.com/download
ollama pull llama3
ollama serve
```

### Linux
```bash
curl -fsSL https://ollama.com/install.sh | sh
ollama pull llama3
ollama serve
```

---

## 2. Project Structure Created

```
d:\chatbot_meditab\ai-chatbot\
├── .gitignore
├── README.md
├── backend\
│   ├── .env                   ← Config (edit this!)
│   ├── main.py                ← FastAPI app
│   ├── requirements.txt       ← Python deps
│   └── venv\                  ← Python venv (git-ignored)
└── frontend\
    ├── chat.js                ← CLI chat client
    ├── package.json
    └── node_modules\          ← npm deps (git-ignored)
```

---

## 3. Start the Backend

### Windows (PowerShell)
```powershell
cd d:\chatbot_meditab\ai-chatbot\backend

# Activate virtual environment
.\venv\Scripts\Activate.ps1

# Start the server
python main.py
```

### macOS / Linux
```bash
cd ai-chatbot/backend
source venv/bin/activate
python main.py
```

> **API running at**: http://localhost:8000  
> **Swagger docs at**: http://localhost:8000/docs

---

## 4. Start the Frontend CLI

Open a **second terminal**:

### Windows
```powershell
cd d:\chatbot_meditab\ai-chatbot\frontend
node chat.js
```

### macOS / Linux
```bash
cd ai-chatbot/frontend
node chat.js
```

---

## 5. Test the API Directly (curl / PowerShell)

```powershell
# PowerShell
Invoke-RestMethod -Uri "http://localhost:8000/chat" `
  -Method POST `
  -ContentType "application/json" `
  -Body '{"message": "Hello! What can you do?", "session_id": "test"}'
```

```bash
# Bash / macOS / Linux
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "Hello! What can you do?", "session_id": "test"}'
```

---

## 6. Environment Variables (`backend/.env`)

Edit `d:\chatbot_meditab\ai-chatbot\backend\.env`:

| Key | Default | Notes |
|-----|---------|-------|
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server URL |
| `OLLAMA_MODEL` | `llama3` | Try `mistral`, `gemma3`, `phi3` |
| `APP_PORT` | `8000` | Backend port |
| `APP_DEBUG` | `true` | Auto-reload on code changes |
| `ALLOWED_ORIGINS` | `http://localhost:3000,...` | CORS origins |

---

## 7. Install Python / Node.js (if missing)

### Python 3.10+
| OS | Command |
|----|---------|
| **Windows** | Download from https://www.python.org/downloads/ |
| **macOS** | `brew install python@3.13` |
| **Ubuntu/Debian** | `sudo apt install python3.12 python3.12-venv` |
| **Fedora** | `sudo dnf install python3.12` |

### Node.js 18+
| OS | Command |
|----|---------|
| **Windows** | Download from https://nodejs.org/ |
| **macOS** | `brew install node` |
| **Ubuntu** | `curl -fsSL https://deb.nodesource.com/setup_22.x \| sudo bash - && sudo apt install nodejs` |

---

## 8. Switching to a Different Model

```bash
# Pull any supported Ollama model
ollama pull mistral
ollama pull gemma3:4b
ollama pull phi3

# Then update backend/.env:
OLLAMA_MODEL=mistral
```

---

## 9. Quick Troubleshooting

| Problem | Fix |
|---------|-----|
| `cannot be loaded, scripts disabled` | Run: `Set-ExecutionPolicy RemoteSigned -Scope CurrentUser` |
| `connection refused :11434` | Start Ollama: `ollama serve` |
| `model not found` | Run: `ollama pull llama3` |
| Port 8000 busy | Change `APP_PORT=8001` in `.env` |
| Slow responses | Llama3 needs 8GB+ RAM; try `phi3` (lighter) |
