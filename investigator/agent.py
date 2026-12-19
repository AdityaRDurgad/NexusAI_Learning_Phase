r"""The investigation agent: a LangGraph ReAct-style loop.

        START -> agent --(tool calls?)--> tools -> agent -> ... -> END
                    \--(no tool calls)--> END   (final answer)

The LLM decides on every turn whether to call a tool (search, read, record) or to answer.
"""
from __future__ import annotations

from typing import Annotated, Callable, TypedDict

from langchain.chat_models import init_chat_model
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from . import config
from .tools import NOTEBOOK, TOOLS, reset_notebook

SYSTEM_PROMPT = """You are an investigation agent. You answer questions ONLY using a collection of \
news articles that you can reach through tools. You have no other knowledge source.

HOW TO INVESTIGATE
1. Plan: break the question into the entities and facts you need (people, companies, dates, publishers).
2. Search: use `search_documents` for concepts/topics and `keyword_search` for exact names. Use short, \
focused queries - one entity or one fact per query. Use the `source` filter when the question names a publisher.
3. Read: if a snippet looks relevant but incomplete, open it with `get_document`.
4. Connect: compare what you found for each entity - shared people, projects, events, partners, dates. \
If a link is missing, run follow-up searches that use the new names or facts you discovered (multi-hop).
5. Record: save each verified fact with `record_finding` and its document ids.
6. Review: call `review_findings`, then write the answer.

RULES
- Every factual claim in the final answer must be supported by a retrieved document and cited like [D0042].
- Never cite an id you did not see in a tool result. Never use outside knowledge or guess.
- If the documents do not contain enough information (or only part of it), say so explicitly: state what \
you found, what is missing, and when nothing is found write "Insufficient information".
- If documents conflict, report the conflict instead of picking one silently.
- Do not stop after one search for a connection/comparison question: look at BOTH sides.
- Budget: aim to finish within about 8-10 tool calls. Once you have enough evidence, stop searching and answer.
- If the question is vague and names no specific entity, do not wander across unrelated topics: pick the \
single most prominent example from your first searches, say clearly which one you chose, and answer for it \
(or ask the user to be more specific in the Gaps section).

FINAL ANSWER FORMAT
**Answer:** a direct answer in 1-3 sentences.
**Evidence:** bullet points, each with the fact and its [Dxxxx] citation(s).
**Gaps / uncertainty:** what could not be verified (write "None" if nothing)."""


class AgentState(TypedDict):
    messages: Annotated[list, add_messages]


def build_agent():
    llm = init_chat_model(config.LLM_MODEL, model_provider=config.LLM_PROVIDER, temperature=0)
    llm_with_tools = llm.bind_tools(TOOLS)

    def call_model(state: AgentState) -> dict:
        response = llm_with_tools.invoke([SystemMessage(SYSTEM_PROMPT)] + state["messages"])
        return {"messages": [response]}

    graph = StateGraph(AgentState)
    graph.add_node("agent", call_model)
    graph.add_node("tools", ToolNode(TOOLS))
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", tools_condition)  # -> "tools" or END
    graph.add_edge("tools", "agent")
    return graph.compile()


def _text(content) -> str:
    """Normalise message content (str or list of blocks) to plain text."""
    if isinstance(content, str):
        return content
    parts = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") == "text":
            parts.append(block.get("text", ""))
    return "".join(parts)


def _finalize_from_notebook(question: str) -> str:
    """Step limit reached: write the best possible answer from the recorded findings only."""
    if not NOTEBOOK:
        return (
            "**Answer:** I reached the maximum number of investigation steps without verified findings.\n"
            "**Gaps / uncertainty:** nothing could be confirmed from the documents. "
            "Try a more specific question (name the entities) or raise MAX_AGENT_STEPS."
        )
    findings = "\n".join(
        f'- ({f["confidence"]}) {f["claim"]} [{", ".join(f["evidence"])}]' for f in NOTEBOOK
    )
    llm = init_chat_model(config.LLM_MODEL, model_provider=config.LLM_PROVIDER, temperature=0)
    prompt = (
        f"Question: {question}\n\nVerified findings (the ONLY facts you may use):\n{findings}\n\n"
        "The investigation hit its step limit. Write the final answer using only these findings, citing "
        "the [Dxxxx] ids, in the format **Answer:** / **Evidence:** / **Gaps / uncertainty:**. "
        "State in Gaps that the investigation was cut off and the answer may be incomplete."
    )
    return _text(llm.invoke(prompt).content)


def investigate(
    question: str,
    agent=None,
    on_step: Callable[[str, str], None] | None = None,
) -> dict:
    """Run one investigation. Returns {"answer", "steps", "tool_calls"}.

    `on_step(kind, text)` is called live with kind in {"call", "result", "answer"}.
    """
    agent = agent or build_agent()
    reset_notebook()
    emit = on_step or (lambda kind, text: None)

    steps: list[dict] = []
    answer = ""
    # Each round = one model call + one tool call, so allow 2 graph steps per round.
    cfg = {"recursion_limit": config.MAX_AGENT_STEPS * 2 + 1}
    try:
        for update in agent.stream(
            {"messages": [HumanMessage(question)]}, config=cfg, stream_mode="updates"
        ):
            for node, payload in update.items():
                for msg in payload["messages"]:
                    if isinstance(msg, AIMessage):
                        for tc in msg.tool_calls:
                            args = ", ".join(f"{k}={v!r}" for k, v in tc["args"].items())
                            steps.append({"tool": tc["name"], "args": tc["args"]})
                            emit("call", f'{tc["name"]}({args})')
                        if not msg.tool_calls:
                            answer = _text(msg.content)
                            emit("answer", answer)
                    elif isinstance(msg, ToolMessage):
                        emit("result", _text(msg.content))
    except GraphRecursionError:
        answer = _finalize_from_notebook(question)
        emit("answer", answer)
    return {"answer": answer, "steps": steps, "tool_calls": len(steps)}
