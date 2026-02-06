import os
from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

# --- THE AUDITOR & WRITER (Claude 3 Haiku) ---
claude_llm = ChatAnthropic(
    model="claude-3-haiku-20240307",
    temperature=0
)

# --- THE SCHOLAR (Gemini Pro) ---
logic_llm = ChatGoogleGenerativeAI(
    model="models/gemini-1.5-pro",  # ✅ Added "models/" prefix
    temperature=0
)

# --- THE SCOUT (Gemini Flash) ---
fast_llm = ChatGoogleGenerativeAI(
    model="models/gemini-1.5-flash",  # ✅ Added "models/" prefix
    temperature=0
)