# src/assistants.py
import os
import re
import json
from datetime import datetime

from dotenv import load_dotenv
from langchain_core.runnables import RunnableConfig
from langchain_openai import ChatOpenAI
from langchain_core.messages import AIMessage, HumanMessage

from .prompts import sales_rep_prompt, support_prompt
from .state import State
from .tools import (
    DEFAULT_USER_ID,
    EscalateToHuman,
    RouteToCustomerSupport,
    cart_tool,
    search_tool,
    set_thread_id,
    set_user_id,
    structured_search_tool,
    view_cart,
)

load_dotenv()

ENABLE_TOOLCALL_SHIM = os.environ.get("ENABLE_TOOLCALL_SHIM", "0").lower() in ("1", "true", "yes")

# Setup LLM
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY") or "Empty"
MODEL_NAME = os.environ.get("MODEL_NAME", "gpt-4o")
BASE_URL = os.environ.get("OPENAI_BASE_URL")

llm = ChatOpenAI(model=MODEL_NAME, api_key=OPENAI_API_KEY, base_url=BASE_URL, temperature=0)

# Tool registration
sales_tools = [
    RouteToCustomerSupport,
    search_tool,
    structured_search_tool,
    cart_tool,
    view_cart,
]
support_tools = [EscalateToHuman]

# Runnable pipelines
sales_runnable = sales_rep_prompt.partial(time=datetime.now) | llm.bind_tools(
    sales_tools,
    tool_choice="none",
    strict=False,
)
support_runnable = support_prompt.partial(time=datetime.now) | llm.bind_tools(
    support_tools,
    tool_choice="none",
    strict=False,
)

# TODO
async def sales_assistant(state: State, config: RunnableConfig, runnable=sales_runnable) -> dict:
    """
    LangGraph node function for running the sales assistant LLM agent.

    This function binds a chat prompt (`sales_rep_prompt`) with tools and invokes
    the LangChain Runnable pipeline. It sets the thread and user IDs and runs the
    agent with the given state and config.

    ---
    Arguments:
    - state (State): LangGraph state with current dialog history.
    - config (RunnableConfig): Config object that contains the `thread_id`.
    - runnable: (optional) The runnable to use; defaults to global `sales_runnable`.

    ---
    Behavior:
    - Extract thread ID from config and set it using `set_thread_id(...)`.
    - Set default user ID via `set_user_id(...)`.
    - Use the given `runnable` to run the assistant logic.

    ---
    Returns:
    - A dictionary with a `"messages"` key containing the new AI message(s).
    Example: `{"messages": [AIMessage(...)]}`
    """
    set_thread_id(config["configurable"]["thread_id"])
    set_user_id(DEFAULT_USER_ID)

    result = await runnable.ainvoke(state, config=config)
    messages = result if isinstance(result, list) else [result]

    if ENABLE_TOOLCALL_SHIM:
        last = messages[-1] if messages else None
        if isinstance(last, AIMessage) and not getattr(last, "tool_calls", None) and isinstance(last.content, str):
            txt = last.content

            # patrón 1: <function=search_tool {"query":"bananas"}></function>
            m = re.search(r"<function\s*=\s*([A-Za-z0-9_]+)\s*(\{.*\})\s*>\s*</function>", txt, re.DOTALL)
            if m:
                tool_name = m.group(1)
                try:
                    tool_args = json.loads(m.group(2))
                    messages[-1] = AIMessage(
                        content="",
                        tool_calls=[{"id": "call_1", "name": tool_name, "args": tool_args}],
                    )
                except Exception:
                    pass
            else:
                # patrón 2: <tool-use> { "tool_call": { "function": {"name": "..."}, "parameters": {...} } } </tool-use>
                m2 = re.search(r"<tool-use>\s*(\{.*?\})\s*</tool-use>", txt, re.DOTALL)
                if m2:
                    blob = m2.group(1)
                    blob = re.sub(r"```(?:json)?\s*|\s*```", "", blob).strip()
                    try:
                        data = json.loads(blob)
                        tc = data.get("tool_call") or {}
                        func = tc.get("function") or {}
                        tool_name = func.get("name")
                        params = tc.get("parameters") or {}
                        if tool_name:
                            messages[-1] = AIMessage(
                                content="",
                                tool_calls=[{"id": "call_1", "name": tool_name, "args": params}],
                            )
                    except Exception:
                        pass

            # fallback heurístico: si no hubo tool_calls, intuye búsqueda
            last = messages[-1]
            if isinstance(last, AIMessage) and not getattr(last, "tool_calls", None):
                # mira el último mensaje de usuario
                user_msgs = [m for m in state.get("messages", []) if isinstance(m, HumanMessage)]
                user_text = user_msgs[-1].content if user_msgs else ""
                if isinstance(user_text, str):
                    lower = user_text.lower()
                    # un detector mínimo de intención de compra/búsqueda
                    if any(k in lower for k in ["buy", "find", "need", "quiero", "buscar", "comprar"]):
                        messages[-1] = AIMessage(
                            content="",
                            tool_calls=[{"id": "call_1", "name": "search_tool", "args": {"query": user_text}}]
                        )

    return {"messages": messages}

def support_assistant(state: State, config: RunnableConfig) -> dict:
    set_thread_id(config["configurable"]["thread_id"])
    return {"messages": support_runnable.invoke(state, config=config)}


def sales_assistant_sync(state, config, runnable=sales_runnable):
    """Run the async sales_assistant in a sync context for the graph node."""
    import asyncio
    return asyncio.run(sales_assistant(state, config, runnable=runnable))