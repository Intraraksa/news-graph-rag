"""Interactive CLI chat with in-memory conversation memory.

Usage: python chat.py [thread_id]
"""

import sys

from dotenv import load_dotenv

load_dotenv()

from langchain_core.messages import HumanMessage  # noqa: E402
from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402

from my_agent.agent import build_graph  # noqa: E402


def main() -> None:
    thread_id = sys.argv[1] if len(sys.argv) > 1 else "local"
    graph = build_graph(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": thread_id}}

    print(f"Phone agent chat (thread '{thread_id}'). Type 'quit' to exit.")
    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user_input:
            continue
        if user_input.lower() in {"quit", "exit", "q"}:
            break

        result = graph.invoke({"messages": [HumanMessage(user_input)]}, config)
        print(f"Agent: {result['messages'][-1].text}")


if __name__ == "__main__":
    main()
