from ddgs import DDGS
import requests
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "rag_search",
            "description": (
                "Search inside the user's uploaded PDF document(s). "
                "Use this when the question is about content that was "
                "uploaded by the user (their document, report, resume, etc.)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query to look up in the PDF."
                    }
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": (
                "Search the live internet for current information — news, "
                "recent events, prices, facts not present in the uploaded PDF, "
                "or anything the model might not know because it's outdated."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query to look up on the web."
                    }
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": (
                "Evaluate a math expression. Use this for any arithmetic, "
                "percentage, or numeric calculation instead of doing it in your head."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "A math expression, e.g. '23 * 4 + 10'"
                    }
                },
                "required": ["expression"]
            }
        }
    },
    {
            "type": "function",
            "function": {
                "name": "casual_chat",
                "description": (
                    "Have a casual conversation with the user. Use this for general chat, greetings, or any non-specific queries."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "A message for casual conversation, e.g. 'Hello, how are you?'"
                        }
                    },
                    "required": ["query"]
                }
            }
        }
]

def run_rag_search(query:str,db):
    docs = db.similarity_search_with_score(query, k=5)
    if not docs:
        return {"answer": "No relevant context found.", "context": ""}
    combined = "\n---\n".join(doc.page_content for doc, score in docs)
    return combined

def run_web_search(query:str):
    with DDGS() as ddgs:
        results = ddgs.text(query, max_results=5)
        if not results:
            return "No relevant web results found."
        combined_results = "\n---\n".join(f"Title: {res['title']}\nLink: {res['href']}" for res in results)
        return combined_results
def run_casual_chat(query:str):
    # This is a placeholder for casual chat functionality.
    # In a real implementation, you might integrate with a conversational AI model.
    return f"Casual chat response to: {query}"
def run_calculator(expression:str):
    try:
        # Evaluate the expression safely
        result = eval(expression, {"__builtins__": None}, {})
        return str(result)
    except Exception as e:
        return f"Error evaluating expression: {str(e)}"
def run_tool(tool_name:str, tool_input:dict, db):
    if tool_name == "rag_search":
        return run_rag_search(tool_input.get("query", ""), db)
    elif tool_name == "web_search":
        return run_web_search(tool_input.get("query", ""))
    elif tool_name == "calculator":
        return run_calculator(tool_input.get("expression", ""))
    elif tool_name == "casual_chat":
        return run_casual_chat(tool_input.get("query", ""))
    else:
        return f"Unknown tool: {tool_name}"