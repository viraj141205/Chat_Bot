# ==============================================================
# main.py  –  FastAPI backend for the AI Chatbot
# Stack  : FastAPI  +  LangChain  +  Ollama (local LLM)
# Author : Generated for MediTab AI Chatbot project
# ==============================================================

# ── Standard-library imports ───────────────────────────────────
import os                        # Read operating-system environment variables
import logging                   # Write structured log messages to the console
from datetime import datetime    # Timestamp when sessions are created
import math                      # Used for safe math evaluation in tools
import json                      # Used to parse LLM suggestion outputs

# ── Third-party imports ────────────────────────────────────────
from fastapi import FastAPI, HTTPException  # Core web framework + HTTP error helper
from fastapi.middleware.cors import CORSMiddleware  # Middleware that adds CORS headers
from pydantic import BaseModel             # Data-validation models (request/response)
from typing import Optional, List, Dict    # Type hints used in function signatures
from dotenv import load_dotenv             # Load KEY=VALUE pairs from a .env file

# ── LangChain imports ──────────────────────────────────────────
# langchain_community is the community-maintained integrations package.
# Ollama class wraps the Ollama HTTP API so LangChain can call it.
from langchain_community.llms import Ollama

# ConversationChain ties together: LLM + memory + prompt into one callable.
from langchain_classic.chains import ConversationChain

# Imports for autonomous agent and tools
from langchain_classic.agents import initialize_agent, AgentType
from langchain_core.tools import Tool

# ConversationBufferWindowMemory stores a rolling window of recent chat history (e.g. last N messages).
from langchain_classic.memory import ConversationBufferWindowMemory

# PromptTemplate lets us define a reusable template with named placeholders.
from langchain_core.prompts import PromptTemplate

# requests is used to ping Ollama's /api/tags endpoint and verify it is up.
import requests


# ──────────────────────────────────────────────────────────────
# SECTION 1 – Configuration
# ──────────────────────────────────────────────────────────────

# Load variables from backend/.env into os.environ (safe no-op if file missing).
load_dotenv()

# Ollama server URL – default points to the local Ollama instance.
OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

# The LLM model name that Ollama should run.  Must be already pulled.
OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "llama3")

# Log level – controls verbosity (DEBUG / INFO / WARNING / ERROR).
LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO").upper()


# ──────────────────────────────────────────────────────────────
# SECTION 2 – Logging setup
# ──────────────────────────────────────────────────────────────

# Configure the root logger so every module in this process uses the same format.
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),   # Convert string → int constant
    format="%(asctime)s | %(levelname)-8s | %(message)s",  # Timestamp + level + message
    datefmt="%Y-%m-%d %H:%M:%S",                       # Human-readable date/time
)
logger = logging.getLogger(__name__)   # Create a logger scoped to this module name


# ──────────────────────────────────────────────────────────────
# SECTION 3 – FastAPI application setup
# ──────────────────────────────────────────────────────────────

# Instantiate the FastAPI app with metadata used by the auto-generated docs (/docs).
app = FastAPI(
    title="AI Chatbot API",
    description=(
        "Conversational AI backend powered by **Ollama** (local LLM) and "
        "**LangChain** with per-session memory.  "
        "Access the interactive docs at `/docs`."
    ),
    version="2.0.0",
)

# ── CORS Middleware ────────────────────────────────────────────
# CORS (Cross-Origin Resource Sharing) headers tell browsers that it is safe
# for a page on one domain to call this API on a different domain.
# allow_origins=["*"]  means any origin is permitted (development-friendly).
# In production, replace ["*"] with a list of your trusted frontend URLs.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # Accept requests from ALL origins
    allow_credentials=True,       # Allow cookies/auth headers to be sent
    allow_methods=["*"],          # Allow GET, POST, PUT, DELETE, OPTIONS, …
    allow_headers=["*"],          # Allow any custom request headers
)

logger.info("FastAPI application created with CORS enabled for all origins.")


# ──────────────────────────────────────────────────────────────
# SECTION 4 – Ollama / LangChain initialisation
# ──────────────────────────────────────────────────────────────

def check_ollama_running() -> bool:
    """
    Ping the Ollama REST API to verify the service is reachable.

    Returns:
        True  – Ollama responded with HTTP 200.
        False – Connection refused or any other error.
    """
    try:
        # /api/tags returns a JSON list of locally pulled models.
        response = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=3)
        return response.status_code == 200   # True only on a successful response
    except requests.exceptions.ConnectionError:
        # Ollama is not running or the URL is wrong.
        return False
    except requests.exceptions.Timeout:
        # The request took longer than 3 seconds – treat as unavailable.
        return False
    except Exception:
        # Catch-all for any unexpected error during the health ping.
        return False


# Create the Ollama LLM object.
# This object is shared across all sessions; it is stateless (no memory).
# The actual conversation memory lives in each session's ConversationBufferMemory.
llm = Ollama(
    base_url=OLLAMA_BASE_URL,   # Where to find the running Ollama server
    model=OLLAMA_MODEL,          # Which model to invoke (must be pulled already)
)
logger.info(f"Ollama LLM initialised — model={OLLAMA_MODEL}, url={OLLAMA_BASE_URL}")

# ── System prompt ──────────────────────────────────────────────
# We use an advanced PromptTemplate that gives the model a clear persona, 
# enforces chain-of-thought reasoning, and includes few-shot examples.
SYSTEM_PROMPT = """You are a highly capable, helpful, and concise AI assistant for MediTab.
Your primary goals are to provide accurate information and assist the user efficiently.

### Instructions:
1. If the user's query is vague or ambiguous, you MUST ask clarifying questions before answering.
2. For complex logic or reasoning tasks, use Chain-of-Thought reasoning. Briefly think step-by-step before stating your final answer.
3. If you do not know the answer, admit it rather than making up information.
4. Keep your final answers concise and well-formatted.

### Example Interaction:
Human: I have a headache, what should I do?
AI: To give you the best advice, could you tell me a bit more? How long have you had the headache, and are you experiencing any other symptoms like fever or nausea?

Current conversation:
{history}
Human: {input}
AI:"""

# Build the reusable PromptTemplate object from the template string above.
prompt = PromptTemplate(
    input_variables=["history", "input"],   # Names that map to {history} and {input}
    template=SYSTEM_PROMPT,                  # The full prompt string with placeholders
)

# ── Session store ──────────────────────────────────────────────
# A plain Python dict maps session_id strings → ConversationChain objects.
# Each ConversationChain carries its own ConversationBufferWindowMemory, so separate
# users/tabs get isolated chat histories without touching each other.
sessions: Dict[str, Dict] = {}
# Structure of each entry:
#   sessions[session_id] = {
#       "chain":      ConversationChain,   # The LangChain chain with memory
#       "created_at": str,                 # ISO timestamp of first message
#       "messages":   int,                 # Running count of human messages
#   }


def get_or_create_session(session_id: str) -> ConversationChain:
    """
    Return an existing ConversationChain for *session_id*, or create a new one.

    Args:
        session_id: A unique string that identifies this conversation.

    Returns:
        A LangChain ConversationChain ready to call .predict(input=…).
    """
    if session_id not in sessions:
        # ConversationBufferWindowMemory only keeps the last 'k' human interactions
        # in memory. This prevents the context window from growing too large.
        memory = ConversationBufferWindowMemory(
            k=10,                   # Only keep the last 10 conversational turns
            human_prefix="Human",   # Prefix prepended to the user's lines in history
            ai_prefix="AI",         # Prefix prepended to the assistant's lines
        )
        # Wire together: LLM + memory + prompt → one callable chain.
        chain = ConversationChain(
            llm=llm,          # The shared Ollama wrapper
            memory=memory,    # Per-session rolling window history
            prompt=prompt,    # The system prompt template
            verbose=False,    # Set True to print the full prompt on every call (debug)
        )
        # Store the chain along with bookkeeping metadata.
        sessions[session_id] = {
            "chain": chain,
            "created_at": datetime.utcnow().isoformat() + "Z",  # UTC ISO timestamp
            "messages": 0,   # Will be incremented each time the user sends a message
        }
        logger.info(f"New session created with WindowMemory(k=10): '{session_id}'")
    # Always return the chain object regardless of whether we just created it.
    return sessions[session_id]["chain"]


# ──────────────────────────────────────────────────────────────
# SECTION 4.5 – Tools and Autonomous Agents
# ──────────────────────────────────────────────────────────────

# 1. Custom Tool Functions
def safe_calculator(expression: str) -> str:
    """Evaluates simple, safe math expressions."""
    try:
        # Create a safe dictionary with math functions but NO builtins (prevents arbitrary code execution)
        allowed_names = {k: v for k, v in math.__dict__.items() if not k.startswith("__")}
        # Evaluate the expression securely
        result = eval(expression, {"__builtins__": {}}, allowed_names)
        return str(result)
    except Exception as e:
        return f"Error evaluating expression: {str(e)}"

def get_current_datetime(query: str = "") -> str:
    """Returns today's date and the current time."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def word_counter(text: str) -> str:
    """Counts words and characters in a given text."""
    words = len(text.split())
    chars = len(text)
    return f"Word count: {words}, Character count: {chars}"

# 2. Wrap functions into LangChain Tool objects
tools = [
    Tool(
        name="Calculator",
        func=safe_calculator,
        description="Useful for when you need to answer questions about math. Input should be a valid mathematical expression (e.g. '5 * (10 + 2)')."
    ),
    Tool(
        name="CurrentDateTime",
        func=get_current_datetime,
        description="Useful for when you need to know the current date or time. Input can be an empty string."
    ),
    Tool(
        name="WordCounter",
        func=word_counter,
        description="Useful for counting words and characters in a given text. Input should be the text to count."
    )
]

# 3. Agent Session Store
# We store agents separately from basic chains to isolate their state.
agent_sessions: Dict[str, Dict] = {}

def get_or_create_agent_session(session_id: str):
    """
    Returns a ZERO_SHOT_REACT_DESCRIPTION agent connected to our tools.
    """
    if session_id not in agent_sessions:
        # Give the agent a memory window, keeping its chat history separate from the basic chain.
        memory = ConversationBufferWindowMemory(
            k=10, 
            memory_key="chat_history"
        )
        # initialize_agent handles the "Decision loop" logic behind the scenes.
        # ZERO_SHOT_REACT_DESCRIPTION reads the tool descriptions and decides on the fly.
        agent_chain = initialize_agent(
            tools,
            llm,
            agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
            verbose=True,                # Prints the agent's internal thoughts to the console
            memory=memory,
            handle_parsing_errors=True   # Recovers gracefully if Ollama's output format breaks
        )
        
        agent_sessions[session_id] = {
            "agent": agent_chain,
            "created_at": datetime.utcnow().isoformat() + "Z",
            "messages": 0
        }
        logger.info(f"New Agent Tool session created: '{session_id}'")
        
    return agent_sessions[session_id]["agent"]


# ──────────────────────────────────────────────────────────────
# SECTION 5 – Pydantic request / response models
# ──────────────────────────────────────────────────────────────
# Pydantic models serve double duty:
#   1. FastAPI uses them to parse & validate incoming JSON automatically.
#   2. They document the API shape in the /docs Swagger UI.

class ChatRequest(BaseModel):
    """Body for POST /chat"""
    message: str                          # The user's text message (required)
    session_id: Optional[str] = "default" # Which conversation context to use


class ChatResponse(BaseModel):
    """Response from POST /chat"""
    reply: str        # The AI's text reply
    session_id: str   # Echo back the session_id so the client can track it


class HealthResponse(BaseModel):
    """Response from GET /health"""
    status: str          # "ok" | "degraded"
    model: str           # Which Ollama model is configured
    ollama_url: str      # The Ollama base URL this server targets
    ollama_online: bool  # True if Ollama actually responded to a ping


class ToolInfo(BaseModel):
    """Metadata for a single tool"""
    name: str
    description: str

class ToolsResponse(BaseModel):
    """Response from GET /tools"""
    tools: List[ToolInfo]


class SessionInfo(BaseModel):
    """Metadata for a single active session (used in GET /sessions)"""
    session_id: str    # The unique key for this session
    created_at: str    # ISO 8601 UTC timestamp
    messages: int      # Number of user messages sent in this session


class SessionsResponse(BaseModel):
    """Response from GET /sessions"""
    total: int                        # Count of active sessions
    sessions: List[SessionInfo]       # Detailed info for each session

class SuggestRequest(BaseModel):
    """Body for POST /suggest-questions"""
    last_message: str

class SuggestResponse(BaseModel):
    """Response from POST /suggest-questions"""
    questions: List[str]

class StarterQuestionsResponse(BaseModel):
    """Response from GET /starter-questions"""
    questions: List[str]


# ──────────────────────────────────────────────────────────────
# SECTION 6 – API Routes
# ──────────────────────────────────────────────────────────────

@app.get("/", tags=["Root"], summary="Root ping")
def root():
    """
    Simple root endpoint.  Confirms the server is responding.

    Returns a welcome message and the configured model name.
    """
    return {
        "message": "🚀 AI Chatbot API is running!",
        "model": OLLAMA_MODEL,
        "docs": "/docs",
    }


# ── GET /health ────────────────────────────────────────────────
@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["Health"],
    summary="Server & Ollama health check",
)
def health():
    """
    Returns the health status of the FastAPI server and the Ollama backend.

    - `status`        – "ok" if Ollama is reachable, otherwise "degraded".
    - `ollama_online` – Boolean result of pinging Ollama's /api/tags endpoint.
    """
    # Ping Ollama to get a real-time online/offline status.
    ollama_online: bool = check_ollama_running()

    # Log a warning when Ollama is unreachable so it surfaces in server logs.
    if not ollama_online:
        logger.warning(
            f"Health check: Ollama is NOT reachable at {OLLAMA_BASE_URL}. "
            "Make sure Ollama is running (`ollama serve`)."
        )

    return HealthResponse(
        status="ok" if ollama_online else "degraded",  # Reflect true availability
        model=OLLAMA_MODEL,
        ollama_url=OLLAMA_BASE_URL,
        ollama_online=ollama_online,
    )


# ── POST /chat ─────────────────────────────────────────────────
@app.post(
    "/chat",
    response_model=ChatResponse,
    tags=["Chat"],
    summary="Send a message and receive an AI reply",
)
def chat(req: ChatRequest):
    """
    Main chat endpoint.

    Flow:
    1. Verify Ollama is running — return 503 immediately if not.
    2. Retrieve or create a ConversationChain for the given session_id.
    3. Call chain.predict() to get the LLM's reply.
    4. Return the reply along with the session_id.

    Raises:
        HTTPException 503 – Ollama is offline / not reachable.
        HTTPException 500 – Any unexpected error from LangChain or Ollama.
    """
    # --- Guard: make sure Ollama is reachable before trying to call it ------
    if not check_ollama_running():
        # 503 Service Unavailable is the correct HTTP status when a dependency is down.
        raise HTTPException(
            status_code=503,
            detail=(
                f"Ollama is not running or not reachable at '{OLLAMA_BASE_URL}'. "
                "Please start Ollama: open a terminal and run `ollama serve`, "
                "or ensure the Ollama desktop app is open."
            ),
        )

    # --- Retrieve (or create) the session's ConversationChain ---------------
    try:
        chain = get_or_create_session(req.session_id)
    except Exception as exc:
        # If session creation itself fails, surface it clearly.
        logger.error(f"Session creation failed for '{req.session_id}': {exc}")
        raise HTTPException(status_code=500, detail=f"Session error: {str(exc)}")

    # --- Call the LLM --------------------------------------------------------
    try:
        logger.info(f"[{req.session_id}] User → '{req.message[:60]}...' ")

        # chain.predict() appends the user's message to memory, builds the full
        # prompt (history + system prompt + new message), sends it to Ollama,
        # and stores the AI reply back into memory – all in one call.
        reply: str = chain.predict(input=req.message)

        # .strip() removes any leading/trailing whitespace from the model output.
        reply = reply.strip()

        # Increment the message counter for this session.
        sessions[req.session_id]["messages"] += 1

        logger.info(f"[{req.session_id}] AI   ← '{reply[:60]}...' ")

        # Return the validated response model.
        return ChatResponse(reply=reply, session_id=req.session_id)

    except Exception as exc:
        # Catch anything from LangChain / the Ollama HTTP layer.
        # Log the full error server-side; send a safe summary to the client.
        logger.error(f"[{req.session_id}] LLM error: {exc}")
        raise HTTPException(
            status_code=500,
            detail=(
                f"The AI model returned an error: {str(exc)}. "
                "Check that the model is pulled (`ollama pull llama3`) and "
                "Ollama is running."
            ),
        )


# ── GET /tools ─────────────────────────────────────────────────
@app.get(
    "/tools",
    response_model=ToolsResponse,
    tags=["Tools"],
    summary="List all autonomous tools available to the agent",
)
def list_tools():
    """Returns a list of all tools that the agent can autonomously use."""
    return ToolsResponse(
        tools=[ToolInfo(name=t.name, description=t.description) for t in tools]
    )


# ── POST /chat-with-tools ──────────────────────────────────────
@app.post(
    "/chat-with-tools",
    response_model=ChatResponse,
    tags=["Chat"],
    summary="Send a message to the autonomous agent with tool access",
)
def chat_with_tools(req: ChatRequest):
    """
    Agent-powered chat endpoint.
    
    The AI uses the ZERO_SHOT_REACT_DESCRIPTION framework to:
    1. Look at your prompt.
    2. Decide if it needs a tool (Calculator, WordCounter, etc).
    3. Run the tool.
    4. Provide the final response.
    """
    if not check_ollama_running():
        raise HTTPException(status_code=503, detail="Ollama is down.")
        
    try:
        agent = get_or_create_agent_session(req.session_id)
        logger.info(f"[{req.session_id}] Agent User → '{req.message[:60]}...' ")
        
        # agent.run() initiates the tool decision loop
        reply: str = agent.run(req.message)
        reply = reply.strip()
        
        agent_sessions[req.session_id]["messages"] += 1
        logger.info(f"[{req.session_id}] Agent AI   ← '{reply[:60]}...' ")
        
        return ChatResponse(reply=reply, session_id=req.session_id)
        
    except Exception as exc:
        logger.error(f"[{req.session_id}] Agent LLM error: {exc}")
        # Return graceful error detailing that a tool or parsing failed
        raise HTTPException(
            status_code=500, 
            detail=f"The agent encountered an error during execution: {str(exc)}"
        )


# ── GET /sessions ──────────────────────────────────────────────
@app.get(
    "/sessions",
    response_model=SessionsResponse,
    tags=["Session"],
    summary="List all active chat sessions",
)
def list_sessions():
    """
    Returns metadata for every active in-memory session.

    Useful for debugging or building an admin dashboard.
    """
    # Build a SessionInfo object for every entry in the sessions dict.
    session_list: List[SessionInfo] = [
        SessionInfo(
            session_id=sid,                         # The unique session key
            created_at=data["created_at"],           # When the session was first used
            messages=data["messages"],               # How many user messages were sent
        )
        for sid, data in sessions.items()            # Iterate over the session store
    ]

    return SessionsResponse(
        total=len(session_list),    # Total count of active sessions
        sessions=session_list,      # The detailed list
    )


# ── DELETE /session/{session_id} ───────────────────────────────
@app.delete(
    "/session/{session_id}",
    tags=["Session"],
    summary="Clear / delete a specific session",
)
def clear_session(session_id: str):
    """
    Deletes the conversation history for the given *session_id*.

    The next message from this session_id will start a completely fresh chat.

    Raises:
        HTTPException 404 – The session_id does not exist in the store.
    """
    if session_id not in sessions:
        # 404 is appropriate – the requested resource does not exist.
        raise HTTPException(
            status_code=404,
            detail=f"Session '{session_id}' not found. It may have never existed or was already cleared.",
        )

    # Remove the entry from the in-memory store; Python garbage-collects the memory.
    del sessions[session_id]
    logger.info(f"Session '{session_id}' deleted by client request.")
    return {"message": f"Session '{session_id}' has been cleared successfully."}


# ── POST /reset ────────────────────────────────────────────────
class ResetRequest(BaseModel):
    """Body for POST /reset"""
    session_id: str

@app.post(
    "/reset",
    tags=["Session"],
    summary="Reset memory for a specific session",
)
def reset_session(req: ResetRequest):
    """
    Resets the conversation history for a specific session ID.
    Clears memory for both standard sessions and agent tool sessions.
    """
    msg = []
    
    if req.session_id in sessions:
        sessions[req.session_id]["chain"].memory.clear()
        msg.append("Basic memory cleared.")
        
    if req.session_id in agent_sessions:
        agent_sessions[req.session_id]["agent"].memory.clear()
        msg.append("Agent memory cleared.")
        
    if not msg:
        return {"message": f"Session '{req.session_id}' does not exist, nothing to reset."}
        
    logger.info(f"Session '{req.session_id}' memory reset via POST /reset.")
    return {"message": " ".join(msg)}


# ── GET /starter-questions ─────────────────────────────────────
@app.get(
    "/starter-questions",
    response_model=StarterQuestionsResponse,
    tags=["Suggestions"],
    summary="Get initial starter questions",
)
def starter_questions():
    """Returns 5 hardcoded general starter questions for new users."""
    questions = [
        "What capabilities do you have?",
        "Can you help me calculate something?",
        "What is the current date and time?",
        "How do you use your autonomous tools?",
        "Can you count the words in a sentence for me?"
    ]
    return StarterQuestionsResponse(questions=questions)


# ── POST /suggest-questions ────────────────────────────────────
@app.post(
    "/suggest-questions",
    response_model=SuggestResponse,
    tags=["Suggestions"],
    summary="Generate contextual follow-up questions",
)
def suggest_questions(req: SuggestRequest):
    """
    Uses the LLM to autonomously generate 3 relevant follow-up questions 
    based on the AI's last message. Returns them as a JSON array.
    """
    if not check_ollama_running():
        # Fallback if offline
        return SuggestResponse(questions=["Could you explain that further?", "What else can you do?"])
        
    prompt_text = f"""
    Based on the following AI message, generate exactly 3 short, engaging follow-up questions a user might ask.
    Return ONLY a valid JSON array of 3 strings. Do not include markdown blocks or any other text.
    
    AI Message: "{req.last_message}"
    
    JSON Output:
    """
    
    try:
        # We use standard llm.invoke (LangChain 0.1+) or llm.predict
        # llm.invoke() is the modern LCEL way for BaseLLM.
        response = llm.invoke(prompt_text)
        
        # Clean up the output in case the LLM wrapped it in markdown code blocks
        clean_json = response.strip()
        if clean_json.startswith("```json"):
            clean_json = clean_json[7:]
        if clean_json.startswith("```"):
            clean_json = clean_json[3:]
        if clean_json.endswith("```"):
            clean_json = clean_json[:-3]
            
        questions = json.loads(clean_json.strip())
        
        # Guarantee we return a list of strings
        if isinstance(questions, list):
            return SuggestResponse(questions=questions[:3])
            
        return SuggestResponse(questions=["Can you tell me more?", "What does that mean?"])
        
    except Exception as e:
        logger.error(f"Error generating suggestions: {e}")
        # Fallback questions if JSON parsing fails
        return SuggestResponse(questions=["Could you elaborate?", "What should I ask next?", "Can you give an example?"])


# ──────────────────────────────────────────────────────────────
# SECTION 7 – Entry point
# ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # This block only runs when you execute the file directly:
    #   python main.py
    # When deploying with uvicorn CLI (uvicorn main:app --reload), it is skipped.

    import uvicorn  # ASGI server that runs FastAPI

    uvicorn.run(
        "main:app",                                               # Module:variable path
        host=os.getenv("APP_HOST", "0.0.0.0"),                   # Bind to all interfaces
        port=int(os.getenv("APP_PORT", "8000")),                  # Port from .env or 8000
        reload=os.getenv("APP_DEBUG", "true").lower() == "true",  # Auto-reload on save
        log_level=LOG_LEVEL.lower(),                              # Sync with our log level
    )
