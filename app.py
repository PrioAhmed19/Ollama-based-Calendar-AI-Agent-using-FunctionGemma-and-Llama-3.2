from typing import TypedDict, Annotated, Sequence
from datetime import datetime
import operator
import json
import re
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from langchain_core.tools import tool
import requests
import os
import pickle
from google.oauth2.credentials import Credentials
from google.auth.transport.requests import Request
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build

SCOPES = ['https://www.googleapis.com/auth/calendar']

class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], operator.add]

# ---------------- Calendar Service ----------------
class CalendarService:
    def __init__(self):
        self.service = None
        self._authenticate()

    def _authenticate(self):
        creds = None
        if os.path.exists('token.pickle'):
            with open('token.pickle', 'rb') as token:
                creds = pickle.load(token)
        if not creds or not creds.valid:
            if creds and creds.expired and creds.refresh_token:
                creds.refresh(Request())
            else:
                flow = InstalledAppFlow.from_client_secrets_file('credentials.json', SCOPES)
                creds = flow.run_local_server(port=0)
            with open('token.pickle', 'wb') as token:
                pickle.dump(creds, token)
        self.service = build('calendar', 'v3', credentials=creds)

    def list_events(self, max_results=10):
        now = datetime.utcnow().isoformat() + 'Z'
        events_result = self.service.events().list(
            calendarId='primary',
            timeMin=now,
            maxResults=max_results,
            singleEvents=True,
            orderBy='startTime'
        ).execute()
        return events_result.get('items', [])

    def create_event(self, summary, start_time, end_time, description=None):
        event = {
            'summary': summary,
            'description': description or '',
            'start': {'dateTime': start_time, 'timeZone': 'UTC'},
            'end': {'dateTime': end_time, 'timeZone': 'UTC'},
        }
        return self.service.events().insert(calendarId='primary', body=event).execute()

    def delete_event(self, event_id):
        self.service.events().delete(calendarId='primary', eventId=event_id).execute()
        return True

calendar_service = CalendarService()

# ---------------- Tools ----------------
@tool
def list_calendar_events(max_results: int = 10) -> str:
    """List upcoming calendar events."""
    try:
        events = calendar_service.list_events(max_results)
        if not events:
            return "No upcoming events found."
        return "\n".join(
            f"ID: {e['id']}\nTitle: {e.get('summary','No title')}\nStart: {e['start'].get('dateTime', e['start'].get('date'))}\n"
            for e in events
        )
    except Exception as e:
        return f"Error listing events: {str(e)}"

@tool
def create_calendar_event(summary: str, start_time: str, end_time: str, description: str = "") -> str:
    """Create a new calendar event (ISO format times)."""
    try:
        event = calendar_service.create_event(summary, start_time, end_time, description)
        return f"Event created: {event['summary']} (ID: {event['id']})"
    except Exception as e:
        return f"Error creating event: {str(e)}"

@tool
def delete_calendar_event(event_id: str) -> str:
    """Delete a calendar event by ID."""
    try:
        calendar_service.delete_event(event_id)
        return f"Event {event_id} deleted successfully."
    except Exception as e:
        return f"Error deleting event: {str(e)}"

# ---------------- LLM Config ----------------
OLLAMA_URL = "http://localhost:11434/api/chat"
PREPROCESSOR_MODEL = "llama3.2"   # fast model for intent extraction
FUNCTION_MODEL = "functiongemma"  # tool-calling model

TOOLS_PAYLOAD = [
    {
        "type": "function",
        "function": {
            "name": "list_calendar_events",
            "description": "List upcoming calendar events.",
            "parameters": {
                "type": "object",
                "properties": {"max_results": {"type": "integer", "default": 10}},
                "required": []
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "create_calendar_event",
            "description": "Create a new calendar event.",
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {"type": "string", "description": "Event title"},
                    "start_time": {"type": "string", "description": "ISO 8601 datetime, e.g. 2025-03-23T09:00:00"},
                    "end_time": {"type": "string", "description": "ISO 8601 datetime, e.g. 2025-03-23T10:00:00"},
                    "description": {"type": "string"}
                },
                "required": ["summary", "start_time", "end_time"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "delete_calendar_event",
            "description": "Delete a calendar event by its ID.",
            "parameters": {
                "type": "object",
                "properties": {"event_id": {"type": "string"}},
                "required": ["event_id"]
            }
        }
    }
]

# ---------------- Step 1: Preprocessor LLM ----------------
def preprocess_user_input(user_message: str) -> str:
    """
    Use a general-purpose LLM to convert vague/incomplete user input
    into a clear, structured instruction for FunctionGemma.
    """
    today = datetime.now().strftime("%Y-%m-%d")
    current_year = datetime.now().year

    system_prompt = f"""You are a calendar assistant pre-processor. Today's date is {today}.

Your job is to take the user's raw input and rewrite it as a clear, complete, unambiguous instruction
that another AI can use to call the right calendar function.

Rules:
- Convert all relative/partial dates to full ISO 8601 format (YYYY-MM-DDThh:mm:ss)
- Assume current year ({current_year}) if no year is given
- If end time is not specified, assume 1 hour after start
- If event title/summary is missing, ask the user (output a question instead)
- If the user just says "list", "show", "what's on my calendar" → rewrite as "List the next 10 calendar events."
- If the user says "create" with a date/time → rewrite as a full creation instruction
- Output ONLY the rewritten instruction. No explanation, no preamble.

Examples:
User: "list all upcoming events" → "List the next 10 upcoming calendar events."
User: "create an event at 23 march, 9 am" → "Create a calendar event titled 'New Event' on 2025-03-23T09:00:00 to 2025-03-23T10:00:00."
User: "delete event abc123" → "Delete the calendar event with ID: abc123."
User: "add meeting tomorrow 3pm" → "Create a calendar event titled 'Meeting' on {today[:8]}XXThh:mm - resolve tomorrow's date."
"""

    payload = {
        "model": PREPROCESSOR_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message}
        ],
        "stream": False
    }

    try:
        response = requests.post(OLLAMA_URL, json=payload)
        response.raise_for_status()
        data = response.json()
        cleaned = data["message"]["content"].strip()
        print(f"\n[Preprocessor] Rewrote to: {cleaned}\n")
        return cleaned
    except Exception as e:
        print(f"[Preprocessor] Error: {e}, using original input.")
        return user_message


# ---------------- Step 2: FunctionGemma Agent ----------------
def call_model(state: AgentState):
    messages = state["messages"]
    last_human = next((m for m in reversed(messages) if isinstance(m, HumanMessage)), None)

    # Only preprocess the latest human message (not tool results being re-fed)
    # Check if last message in state is a tool result (ToolMessage)
    from langchain_core.messages import ToolMessage
    last_msg = messages[-1]
    is_tool_result = isinstance(last_msg, ToolMessage)

    messages_payload = [
        {
            "role": "system",
            "content": (
                "You are a calendar assistant. Use the provided tools to fulfill every calendar request. "
                "Always call a tool — never just describe what you would do."
            )
        }
    ]

    for msg in messages:
        if isinstance(msg, HumanMessage):
            messages_payload.append({"role": "user", "content": msg.content})
        elif isinstance(msg, AIMessage):
            if msg.content:
                messages_payload.append({"role": "assistant", "content": msg.content})
        elif isinstance(msg, ToolMessage):
            messages_payload.append({"role": "tool", "content": msg.content})

    payload = {
        "model": FUNCTION_MODEL,
        "messages": messages_payload,
        "tools": TOOLS_PAYLOAD,
        "stream": False
    }

    response = requests.post(OLLAMA_URL, json=payload)
    response.raise_for_status()
    data = response.json()

    if "tool_calls" in data["message"] and data["message"]["tool_calls"]:
        tool_calls = []
        for i, tc in enumerate(data["message"]["tool_calls"]):
            fn = tc.get("function", {})
            tool_calls.append({
                "name": fn.get("name", ""),
                "args": fn.get("arguments", {}),
                "id": f"call_{i}",
                "type": "tool_call",
            })
        return {"messages": [AIMessage(content="", tool_calls=tool_calls)]}

    return {"messages": [AIMessage(content=data["message"]["content"])]}


def should_continue(state: AgentState):
    last_message = state["messages"][-1]
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "tools"
    return "end"


def create_agent():
    workflow = StateGraph(AgentState)
    workflow.add_node("agent", call_model)
    workflow.add_node("tools", ToolNode([list_calendar_events, create_calendar_event, delete_calendar_event]))
    workflow.set_entry_point("agent")
    workflow.add_conditional_edges("agent", should_continue, {"tools": "tools", "end": END})
    workflow.add_edge("tools", "agent")
    return workflow.compile()


# ---------------- Run Agent ----------------
def run_agent():
    app = create_agent()
    print("Calendar Agent started. Type 'quit' to exit.")
    messages = []

    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in ["quit", "exit", "q"]:
            print("Goodbye!")
            break
        if not user_input:
            continue

        # Step 1: Preprocess vague input into a clean instruction
        clean_instruction = preprocess_user_input(user_input)

        # Step 2: Feed clean instruction to FunctionGemma
        messages.append(HumanMessage(content=clean_instruction))
        result = app.invoke({"messages": messages})
        messages = result["messages"]

        last_message = messages[-1]
        if isinstance(last_message, AIMessage) and last_message.content:
            print(f"Agent: {last_message.content}\n")

if __name__ == "__main__":
    run_agent()
