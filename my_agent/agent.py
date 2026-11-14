"""Graph construction for the phone agent."""

from langgraph.graph import START, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from my_agent.utils.nodes import chatbot
from my_agent.utils.state import State
from my_agent.utils.tools import TOOLS


def build_graph(checkpointer=None):
    """Build and compile the tool-calling chatbot graph.

    START -> chatbot; if the reply has tool calls -> tools -> chatbot, else END.
    See docs/agent_workflow.mmd for the full workflow.

    Pass a checkpointer (e.g. InMemorySaver) for memory when running locally.
    LangGraph Server / `langgraph dev` provides its own persistence, so the
    exported `graph` below is compiled without one.
    """
    builder = StateGraph(State)
    builder.add_node("chatbot", chatbot)
    # Tool errors come back as ToolMessages so the model can recover.
    builder.add_node("tools", ToolNode(TOOLS, handle_tool_errors=True))
    builder.add_edge(START, "chatbot")
    builder.add_conditional_edges("chatbot", tools_condition)
    builder.add_edge("tools", "chatbot")
    return builder.compile(checkpointer=checkpointer)


# Exported for LangGraph Server / langgraph.json
graph = build_graph()
