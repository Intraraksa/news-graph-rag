"""Unit tests for my_agent.utils.nodes: the chatbot node, get_model and SYSTEM_PROMPT."""

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from my_agent.utils import nodes
from tests.fakes import alternating_history, as_pairs


@pytest.fixture
def bedrock_constructor(monkeypatch):
    """Replace ChatBedrockConverse with a recorder; returns the list of kwargs per construction."""
    constructions = []

    def fake_constructor(**kwargs):
        constructions.append(kwargs)
        return object()

    monkeypatch.setattr(nodes, "ChatBedrockConverse", fake_constructor)
    return constructions


# --- chatbot node -----------------------------------------------------------


def test_chatbot_sends_system_prompt_as_first_message(scripted_model):
    model = scripted_model("Hello")

    nodes.chatbot({"messages": [HumanMessage("Hi")]})

    assert (model.calls[0][0].type, model.calls[0][0].content) == ("system", nodes.SYSTEM_PROMPT)


def test_chatbot_sends_history_after_system_prompt_in_original_order(scripted_model):
    model = scripted_model("Fine, thanks")
    history = [HumanMessage("Hi"), AIMessage("Hello"), HumanMessage("How are you?")]

    nodes.chatbot({"messages": history})

    assert as_pairs(model.calls[0][1:]) == [
        ("human", "Hi"),
        ("ai", "Hello"),
        ("human", "How are you?"),
    ]


def test_chatbot_with_empty_history_sends_only_system_prompt(scripted_model):
    model = scripted_model("Hello")

    nodes.chatbot({"messages": []})

    assert [message.type for message in model.calls[0]] == ["system"]


def test_chatbot_passes_long_history_through_unchanged(scripted_model):
    model = scripted_model("Still here")
    history = alternating_history(100)  # 200 messages

    nodes.chatbot({"messages": history})

    assert model.calls[0][1:] == history


def test_chatbot_returns_exactly_the_model_reply_under_messages(scripted_model):
    reply = AIMessage("We open at nine.")
    scripted_model(reply)

    update = nodes.chatbot({"messages": [HumanMessage("When do you open?")]})

    assert update == {"messages": [reply]}


def test_chatbot_calls_the_model_once_per_turn(scripted_model):
    model = scripted_model("Hello")

    nodes.chatbot({"messages": [HumanMessage("Hi")]})

    assert len(model.calls) == 1


def test_chatbot_propagates_model_exception(scripted_model):
    scripted_model(RuntimeError("bedrock throttled"))

    with pytest.raises(RuntimeError, match="bedrock throttled"):
        nodes.chatbot({"messages": [HumanMessage("Hi")]})


# --- get_model ----------------------------------------------------------------


def test_get_model_uses_model_id_from_env(monkeypatch, bedrock_constructor):
    monkeypatch.setenv("BEDROCK_MODEL_ID", "us.amazon.nova-2-lite-v1:0")

    nodes.get_model()

    assert bedrock_constructor[0]["model"] == "us.amazon.nova-2-lite-v1:0"


def test_get_model_defaults_to_nova_micro_when_model_id_unset(monkeypatch, bedrock_constructor):
    monkeypatch.delenv("BEDROCK_MODEL_ID", raising=False)

    nodes.get_model()

    assert bedrock_constructor[0]["model"] == "us.amazon.nova-micro-v1:0"


def test_get_model_uses_region_from_env(monkeypatch, bedrock_constructor):
    monkeypatch.setenv("AWS_DEFAULT_REGION", "eu-west-1")

    nodes.get_model()

    assert bedrock_constructor[0]["region_name"] == "eu-west-1"


def test_get_model_defaults_to_us_east_1_when_region_unset(monkeypatch, bedrock_constructor):
    monkeypatch.delenv("AWS_DEFAULT_REGION", raising=False)

    nodes.get_model()

    assert bedrock_constructor[0]["region_name"] == "us-east-1"


def test_get_model_caps_max_tokens_at_1024(bedrock_constructor):
    nodes.get_model()

    assert bedrock_constructor[0]["max_tokens"] == 1024


def test_get_model_returns_same_instance_on_repeated_calls(bedrock_constructor):
    first = nodes.get_model()

    second = nodes.get_model()

    assert first is second


def test_get_model_constructs_the_client_only_once(bedrock_constructor):
    nodes.get_model()
    nodes.get_model()

    assert len(bedrock_constructor) == 1


# --- SYSTEM_PROMPT (static, keyword-based) -----------------------------------


@pytest.mark.parametrize("instruction", ["short", "no markdown", "spoken", "emojis"])
def test_system_prompt_mentions_phone_style_instruction(instruction):
    assert instruction in nodes.SYSTEM_PROMPT.lower()


@pytest.mark.parametrize("markdown_char", ["*", "#", "`", "_", "[", "|"])
def test_system_prompt_contains_no_markdown_syntax(markdown_char):
    assert markdown_char not in nodes.SYSTEM_PROMPT


def test_system_prompt_is_under_600_characters():
    """A phone prompt should stay compact; 600 chars is a loose ceiling, not a spec."""
    assert len(nodes.SYSTEM_PROMPT) < 600
