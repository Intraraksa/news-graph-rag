"""State definition for the phone agent graph."""

from langgraph.graph import MessagesState


class State(MessagesState):
    """Chat state. `messages` uses the add_messages reducer (append / update by id)."""
