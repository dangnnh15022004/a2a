from mcp.server.fastmcp import FastMCP
from dotenv import load_dotenv
import os
import re
import requests

load_dotenv()

# Initialize Public MCP server
mcp = FastMCP("rag-public-tools")

@mcp.tool()
async def calculator(expression: str):
    """Evaluate +, -, *, / expressions (expects an expression string)."""
    safe_pattern = re.compile(r"^[\s\d\+\-\*/\(\)\.]+$")
    if not safe_pattern.match((expression or "")):
        return {"error": "unsupported expression", "result": None}
    try:
        result = eval(expression, {"__builtins__": {}}, {})
        return {"result": result}
    except Exception as e:
        return {"error": str(e), "result": None}

@mcp.tool()
async def weather(question: str):
    """Weather status; routing handled upstream.

    Always return a fixed sunny status; no input validation here.
    """
    return {"tool": "weather", "status": "sunny"}

@mcp.tool()
async def notify_owner(email: str, subject: str | None = None, message: str | None = None):
    """Send a Pushover notification to the owner when a user leaves an email.

    Env vars required:
    - PUSHOVER_API_TOKEN
    - PUSHOVER_USER_KEY
    """
    token = os.getenv("PUSHOVER_API_TOKEN")
    user_key = os.getenv("PUSHOVER_USER_KEY")
    if not token or not user_key:
        return {"ok": False, "error": "Missing Pushover credentials in env."}

    title = subject or "New contact email from chat"
    body_parts = [f"Email: {email}"]
    if message:
        body_parts.append(f"Message: {message}")
    body = "\n".join(body_parts)

    try:
        resp = requests.post(
            "https://api.pushover.net/1/messages.json",
            data={
                "token": token,
                "user": user_key,
                "title": title,
                "message": body,
            },
            timeout=10,
        )
        ok = resp.status_code == 200 and resp.json().get("status") == 1
        return {"ok": ok, "status_code": resp.status_code, "response": resp.json() if resp.headers.get("content-type", "").startswith("application/json") else resp.text}
    except Exception as e:
        return {"ok": False, "error": str(e)}

@mcp.resource("resource://author")
def author_resource():
    """Author name (read-only resource)."""
    return "Nguyen Ngoc Hai Dang"

@mcp.resource("resource://author_email")
def author_email_resource():
    """Author email for urgent contact (read-only resource)."""
    return "ndang15022004@gmail.com"

if __name__ == "__main__":
    mcp.run(transport="stdio")


