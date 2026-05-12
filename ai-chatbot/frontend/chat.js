// frontend/chat.js
// A simple Node.js client that talks to the FastAPI backend
// Run with:  node chat.js

const readline = require("readline");

const API_URL     = "http://localhost:8000/chat";
const SESSION_ID  = `session-${Date.now()}`;

const rl = readline.createInterface({
  input:  process.stdin,
  output: process.stdout,
});

async function sendMessage(message) {
  const res = await fetch(API_URL, {
    method:  "POST",
    headers: { "Content-Type": "application/json" },
    body:    JSON.stringify({ message, session_id: SESSION_ID }),
  });

  if (!res.ok) {
    const err = await res.text();
    throw new Error(`API error ${res.status}: ${err}`);
  }

  const data = await res.json();
  return data.reply;
}

function prompt() {
  rl.question("\nYou: ", async (input) => {
    const text = input.trim();
    if (!text) { prompt(); return; }
    if (text.toLowerCase() === "exit" || text.toLowerCase() === "quit") {
      console.log("\n👋 Bye!");
      rl.close();
      return;
    }

    try {
      const reply = await sendMessage(text);
      console.log(`\nAI: ${reply}`);
    } catch (err) {
      console.error(`\n❌ Error: ${err.message}`);
    }
    prompt();
  });
}

console.log("🤖 AI Chatbot - Node.js Client");
console.log(`   Backend : ${API_URL}`);
console.log(`   Session : ${SESSION_ID}`);
console.log('   Type "exit" or "quit" to stop.\n');
prompt();
