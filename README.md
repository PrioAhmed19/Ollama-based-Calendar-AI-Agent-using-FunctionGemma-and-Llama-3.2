# 📅 AI Calendar Agent

A local AI-powered Google Calendar assistant built with **LangGraph**, **FunctionGemma**, and a two-LLM pipeline architecture. Talk to your calendar in plain English — the agent handles the rest.

---

## 🧠 How It Works

This agent uses a **two-stage LLM pipeline** to reliably handle natural language calendar requests:

```
User Input (messy, vague)
        ↓
  [ Preprocessor LLM — llama3.2 ]
  Converts natural language → clean, structured instruction with ISO dates
        ↓
  [ FunctionGemma ]
  Calls the right calendar tool with correct parameters
        ↓
  Google Calendar API
```

**Why two LLMs?**  
FunctionGemma excels at structured tool-calling but struggles with ambiguous natural language and date parsing. A general-purpose model (llama3.2) handles the NLU layer, so FunctionGemma always receives clean, unambiguous instructions.

---

## ✨ Features

- 📋 **List** upcoming Google Calendar events
- ➕ **Create** events using natural language (e.g. *"add a meeting tomorrow at 3pm"*)
- 🗑️ **Delete** events by ID
- 🕐 **Smart date parsing** — resolves partial dates, relative times, and missing end times automatically
- 🔒 **Fully local LLMs** via [Ollama](https://ollama.com) — no data sent to external AI services

---

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| Agent framework | [LangGraph](https://github.com/langchain-ai/langgraph) |
| Tool-calling LLM | FunctionGemma (via Ollama) |
| Preprocessor LLM | llama3.2 (via Ollama) |
| Calendar integration | Google Calendar API v3 |
| Auth | OAuth 2.0 |

---

## 🚀 Setup

### 1. Clone the repo

```bash
git clone https://github.com/PrioAhmed19/Locally-hosted-Calendar-AI-Agent-Using-Ollama
cd your-repo-name
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Pull the required Ollama models

Make sure [Ollama](https://ollama.com) is installed and running, then pull the models:

```bash
ollama pull llama3.2
ollama pull functiongemma
```

### 4. Set up Google Calendar API credentials

1. Go to [Google Cloud Console](https://console.cloud.google.com/)
2. Create a new project (or select an existing one)
3. Enable the **Google Calendar API**
4. Go to **APIs & Services → Credentials → Create Credentials → OAuth 2.0 Client ID**
5. Set application type to **Desktop App**
6. Download the credentials JSON and save it as `credentials.json` in the project root

### 5. Run the agent

```bash
python app.py
```

On first run, a browser window will open for Google OAuth authentication. After that, a `token.pickle` file is saved locally for future sessions.

---

## 💬 Example Usage

```
You: list my upcoming events
[Preprocessor] Rewrote to: List the next 10 upcoming calendar events.
Agent: Here are your upcoming events: ...

You: create a dentist appointment on March 23 at 9am
[Preprocessor] Rewrote to: Create a calendar event titled 'Dentist Appointment' on 2025-03-23T09:00:00 to 2025-03-23T10:00:00.
Agent: Event created: Dentist Appointment (ID: abc123xyz)

You: delete event abc123xyz
[Preprocessor] Rewrote to: Delete the calendar event with ID: abc123xyz.
Agent: Event abc123xyz deleted successfully.
```

---

## 📁 Project Structure

```
├── app.py               # Main agent code
├── requirements.txt     # Python dependencies
├── credentials.json     # Google OAuth credentials (not committed)
├── token.pickle         # Auth token (auto-generated, not committed)
└── README.md
```

---

## 🔒 Security Notes

> ⚠️ **Never commit `credentials.json` or `token.pickle` to GitHub.**

Add them to your `.gitignore`:

```
credentials.json
token.pickle
```

---

## 📄 License

MIT License — feel free to use and modify.
