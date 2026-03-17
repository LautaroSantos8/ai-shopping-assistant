# src/web_search_mcp.py
import os
import asyncio
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_core.tools import tool
import logging

logger = logging.getLogger(__name__)


async def _load_brave_tool():
    """
    TODO: Implement the MCP client connection for Brave search with proper error handling.

    This function should:
    1. Check if BRAVE_API_KEY exists in environment variables
    2. If no API key, return a fallback tool that explains web search is unavailable
    3. If API key exists, create a MultiServerMCPClient with:
       - Command: "npx"
       - Args: ["-y", "@brave/brave-search-mcp-server", "--transport", "stdio", "--brave-api-key", <key>]
       - Transport: "stdio"
    4. Get tools from the client and filter for the tools you want.
    5. Handle any exceptions and return appropriate fallback tools

    Returns:
        List of tools (always return a list, even with fallback tools)
    """
    brave_api_key = os.environ.get("BRAVE_API_KEY", "").strip()

    @tool
    def brave_web_search_unavailable(query: str = "") -> str:
        """Fallback cuando falta la API key."""
        return (
            "Web search unavailable: set BRAVE_API_KEY in .env to enable Brave Search."
        )

    if not brave_api_key:
        return [brave_web_search_unavailable]

    try:
        client = MultiServerMCPClient(
            {
                "brave": {
                    "transport": "stdio",
                    "command": "npx",
                    "args": [
                        "-y",
                        "@brave/brave-search-mcp-server",
                        "--transport",
                        "stdio",
                        "--brave-api-key",
                        brave_api_key,
                    ],
                }
            }
        )

        tools = await client.get_tools()
        brave_tools = [
            t for t in tools if getattr(t, "name", "").lower().find("brave") != -1
        ]

        if brave_tools:
            return brave_tools
        if tools:
            return tools

        @tool
        def brave_web_search(query: str = "") -> str:
            """Stub si el servidor no expuso ninguna tool usable."""
            return "Brave web search tool loaded, but no tools were returned by the MCP server."

        return [brave_web_search]

    except Exception as e:
        logger.exception("Failed to load Brave MCP tools: %s", e)

        @tool
        def brave_web_search_error(query: str = "") -> str:
            """Fallback si falla el arranque del MCP server."""
            return f"Brave web search is temporarily unavailable: {e}"

        return [brave_web_search_error]


def get_brave_web_search_tool_sync():
    """Safe sync wrapper for Streamlit."""
    try:
        return asyncio.run(_load_brave_tool())
    except RuntimeError:

        @tool
        def brave_web_search_fallback(query: str = "") -> str:
            """Fallback cuando no se puede inicializar dentro de un event loop activo."""
            return "Brave web search can't initialize inside a running event loop."

        return [brave_web_search_fallback]
