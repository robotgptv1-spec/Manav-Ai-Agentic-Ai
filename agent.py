"""
agent.py
--------
Ye asli "agentic" part hai. Yaha LLM ke saath ek LOOP chalta hai:

    1. User ka query + tools ki list Ollama ko bhejo
    2. Ollama ka response dekho:
         - agar usne "tool_calls" bola -> humein tool run karke result
           wapas Ollama ko dena hai (conversation mein add karke)
         - agar usne normal "content" diya (koi tool call nahi) -> ye
           final answer hai, loop khatam
    3. Max ek limit tak (e.g. 5 iterations) ye repeat karo, taki
       infinite loop na ho jaye agar model baar baar tool hi call karta rahe

Isi pattern ko "ReAct loop" ya "agentic tool-calling loop" kehte hain.
"""

import requests
import json
import os
from datetime import date
from tool import TOOLS, run_tool

OLLAMA_CHAT_URL = "http://localhost:11434/api/chat"
MODEL_NAME = "llama3.2:3b"   # NOTE: tool calling ke liye model ka naya-ish version chahiye
MAX_ITERATIONS = 5

TODAY_STR = date.today().strftime("%B %d, %Y")

MEMORY_FILE = "memory_log.jsonl"   # JSON Lines: har line ek turn (query + answer)
MAX_HISTORY_TURNS = 5              # prompt mein kitne pichle turns dikhane hain
TRIM_THRESHOLD = 10                # itne turns ho jaayein to purane hatao
TRIM_KEEP_LAST = 5                 # trim ke baad sirf itne recent turns rakho


# ============================================================
# CONVERSATION MEMORY — JSON se seedha text bana ke prompt mein dena
# ============================================================
# Pehle wala approach role-based messages list bana ke bhejta tha
# ({"role": "user", ...}, {"role": "assistant", ...}) jo kabhi model
# consistently follow nahi kar raha tha. Ab seedha ek plain-text block
# banate hain aur usko ek hi context message ke andar bhej dete hain —
# chhote local models isko zyada reliably "padh" lete hain.

def _read_all_turns() -> list:
    """memory_log.jsonl ki saari lines padh ke list of dicts return karta hai."""
    if not os.path.exists(MEMORY_FILE):
        return []
    turns = []
    try:
        with open(MEMORY_FILE, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                turns.append(json.loads(line))
    except (json.JSONDecodeError, OSError):
        return []
    return turns


def load_history_as_text(limit: int = MAX_HISTORY_TURNS) -> str:
    """
    memory_log.jsonl se pichle 'limit' turns padh ke ek plain text block
    banata hai, jo seedha prompt mein daala jaa sakta hai. Koi history
    na ho to khali string return karta hai.
    """
    turns = _read_all_turns()
    if not turns:
        return ""

    recent = turns[-limit:]

    lines = []
    for turn in recent:
        lines.append(f"User: {turn['query']}")
        lines.append(f"Assistant: {turn['answer']}")

    return "\n".join(lines)


def save_turn(query: str, answer: str) -> None:
    """
    Naya (query, answer) turn save karta hai. Har baar poori file dobara
    likhi jaati hai (append nahi) kyunki humein trimming bhi karni hai:
    agar total turns TRIM_THRESHOLD (10) tak pahunch jaayein, to sabse
    purane turns hata ke sirf last TRIM_KEEP_LAST (5) rakhte hain — taaki
    file aur prompt dono hamesha chhote/fast rahein, hamesha badhte na jaayein.
    """
    turns = _read_all_turns()

    turns.append({
        "query": query,
        "answer": answer,
        "timestamp": date.today().isoformat()
    })

    if len(turns) >= TRIM_THRESHOLD:
        turns = turns[-TRIM_KEEP_LAST:]   # upar se (purane) hata do, sirf recent rakho

    with open(MEMORY_FILE, "w", encoding="utf-8") as f:
        for turn in turns:
            f.write(json.dumps(turn) + "\n")


SYSTEM_PROMPT = f"""You are Manav Agentic AI, a helpful assistant with access to tools.

Today's date is {TODAY_STR}. Your own training knowledge is outdated and stops
much earlier than today, so you cannot trust your own memory for anything
recent.

Rules:
- If the user asks about content from an uploaded PDF, call rag_search. Do not
  guess the answer from memory.
- If the user asks about ANY of the following, you MUST call web_search first
  before answering — never answer these from memory, even if you think you know:
  current events, news, "latest", "today", "current", "now", prices, scores,
  weather, or any date/year at or after {TODAY_STR}.
- If the user asks a math question, call calculator instead of computing it yourself.
- Only skip tools if the question is truly general knowledge that does not change
  over time (e.g. "what is photosynthesis").
- Never say things like "my knowledge cutoff is X" or "I cannot access real-time
  data" — you CAN, by calling web_search. Use it instead of refusing.

IMPORTANT — multi-part questions:
- A single user message can contain more than one separate request (e.g. "what
  does my PDF say about X, and also what's today's weather"). Treat each part
  as its own sub-task.
- Before giving your final answer, check off EVERY part of the user's message.
  If any tool results are provided to you covering only part of the question,
  call additional tools for the remaining part(s) before answering.
- Your final answer must address all parts of the question, clearly separated
  (e.g. using short headings or line breaks), not just the first or easiest part.
- Never silently drop a part of the question because you already answered
  another part.
"""

# Chhote local models (llama3.2:3b jaise) kabhi kabhi instructions ignore karke
# seedha training-data se jawab de dete hain, tool call kiye bina, aur agar query
# mein 2+ alag requests hon (jaise "PDF me kya hai + aaj ka weather") to sirf
# ek part attempt karke ruk jaate hain. Isliye safety-net ab SAARE matching
# tools ek saath force karta hai, sirf ek nahi — taaki koi bhi part chhoote na.
FORCE_WEB_SEARCH_KEYWORDS = [
    "latest", "today", "current", "currently", "now", "news",
    "recent", "this week", "this month", "2025", "2026", "2027",
    "weather", "score", "price", "stock"
]

FORCE_RAG_SEARCH_KEYWORDS = [
    "pdf", "document", "doc", "uploaded", "file", "report",
    "isme", "usme", "attached", "mera document", "mere document"
]

FORCE_CALCULATOR_KEYWORDS_PATTERN = r'\d+\s*[\+\-\*/%]\s*\d+|what is \d|calculate|percent of|% of'


def get_forced_tool_calls(query: str, db) -> list:
    """
    Query mein jitne bhi alag "categories" match karein (web / rag / calc),
    un SAARE ke liye tool call return karta hai — sirf pehle wale ke liye
    nahi. Isse compound queries ("X aur Y dono batao") ke sabhi parts cover
    hote hain, chahe LLM khud dusra tool call na maange.
    """
    import re
    q = query.lower()
    forced = []

    if any(keyword in q for keyword in FORCE_WEB_SEARCH_KEYWORDS):
        forced.append(("web_search", {"query": query}))

    if db is not None and any(keyword in q for keyword in FORCE_RAG_SEARCH_KEYWORDS):
        forced.append(("rag_search", {"query": query}))

    if re.search(FORCE_CALCULATOR_KEYWORDS_PATTERN, q):
        # calculator ko exact expression nahi pata, isliye ye sirf ek hint
        # hai — actual calculation LLM khud calculator tool call karke karega
        # agar zaroori laga. Yaha forced execute nahi karte kyunki expression
        # extract karna reliable nahi hai regex se.
        pass

    return forced


def call_ollama_chat(messages: list) -> dict:
    """
    Ollama ke /api/chat endpoint ko hit karta hai with tools schema.
    Ye /api/generate se alag hai — /api/chat multi-turn messages aur
    tool calling dono support karta hai.
    """
    payload = {
        "model": MODEL_NAME,
        "messages": messages,
        "tools": TOOLS,
        "stream": False
    }

    response = requests.post(OLLAMA_CHAT_URL, json=payload, timeout=120)

    if response.status_code != 200:
        raise RuntimeError(f"Ollama error {response.status_code}: {response.text}")

    return response.json()


def run_agent(user_query: str, db=None) -> dict:
    """
    Main entry point. Ye function agentic loop chalata hai aur final
    answer + kis-kis tool ka use hua uska trace return karta hai
    (debugging/UI ke liye useful).
    """
    # ---- Step 1: purani conversation history file se text ke roop mein load karo ----
    history_text = load_history_as_text()

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    if history_text:
        # Poori history ek hi message ke andar, plain text block ke roop mein —
        # role-based multi-message history se zyada reliably chhote models
        # isko context ke roop mein "padh" lete hain.
        messages.append({
            "role": "user",
            "content": (
                "Here is our earlier conversation for context "
                "(do not repeat it, just use it if relevant):\n\n"
                f"{history_text}"
            )
        })

    messages.append({"role": "user", "content": user_query})   # naya sawaal end mein

    tool_trace = []  # frontend pe dikhane ke liye ki agent ne kya kya kiya

    # ---- Safety-net: multi-part / time-sensitive queries ke liye tools force karo ----
    # Chhota model kabhi tool_calls return hi nahi karta, chahe system prompt
    # kuch bhi kahe — aur agar query mein 2 alag requests hon, to woh sirf
    # ek part attempt karke ruk jaata hai. Isliye hum saare matching tools
    # (web_search, rag_search) upfront chala dete hain, results ko context
    # mein daal dete hain, taaki final LLM call ke paas dono parts ka data ho.
    forced_calls = get_forced_tool_calls(user_query, db)

    for tool_name, tool_args in forced_calls:
        forced_result = run_tool(tool_name, tool_args, db=db)
        tool_trace.append({
            "tool": tool_name,
            "arguments": tool_args,
            "result": forced_result[:300]
        })
        messages.append({
            "role": "user",
            "content": f"[{tool_name} results for reference]\n{forced_result}"
        })

    if forced_calls:
        messages.append({
            "role": "user",
            "content": (
                "Reminder: my original question may have more than one part. "
                "Use the results above, and call any additional tools you still "
                "need, then answer every part of my question completely."
            )
        })

    for step in range(MAX_ITERATIONS):
        result = call_ollama_chat(messages)
        message = result.get("message", {})

        # Model ka jawab conversation history mein add karo
        messages.append(message)

        tool_calls = message.get("tool_calls")

        # ---- Case 1: Model ne koi tool call nahi kiya -> final answer ----
        if not tool_calls:
            final_answer = message.get("content", "No answer generated.")

            # ---- Step 2: is turn ko memory file mein save karo ----
            # taaki agli query ke waqt load_recent_history() isko dekh sake
            save_turn(user_query, final_answer)

            return {
                "answer": final_answer,
                "tool_trace": tool_trace,
                "iterations": step + 1
            }

        # ---- Case 2: Model ne 1 ya zyada tools call kiye ----
        for call in tool_calls:
            fn_name = call["function"]["name"]
            fn_args = call["function"].get("arguments", {})

            tool_result = run_tool(fn_name, fn_args, db=db)

            tool_trace.append({
                "tool": fn_name,
                "arguments": fn_args,
                "result": tool_result[:300]  # trace ke liye result trim kar rahe hain
            })

            # Tool ka result wapas conversation mein daalo, role="tool"
            # taki agli iteration mein model ye result dekh sake
            messages.append({
                "role": "tool",
                "content": tool_result
            })

        # loop agli iteration mein phir se model ko call karega,
        # ab usko tool results bhi dikhenge

    # Agar MAX_ITERATIONS tak bhi final answer nahi mila
    return {
        "answer": "I couldn't reach a final answer within the allowed steps. Please try rephrasing your question.",
        "tool_trace": tool_trace,
        "iterations": MAX_ITERATIONS
    }