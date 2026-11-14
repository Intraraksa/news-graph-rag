"""chat.py CLI loop, driven through scripted stdin and a fake model behind the real graph."""

import importlib
import sys

import pytest

from tests.fakes import as_pairs

BANNER_LOCAL = "Phone agent chat (thread 'local'). Type 'quit' to exit.\n"


@pytest.fixture
def chat_module(monkeypatch):
    """Fresh import of chat.py with load_dotenv neutralised so .env is never read."""
    monkeypatch.setattr("dotenv.load_dotenv", lambda *args, **kwargs: False)
    monkeypatch.delitem(sys.modules, "chat", raising=False)
    monkeypatch.setattr(sys, "argv", ["chat.py"])
    return importlib.import_module("chat")


@pytest.fixture
def scripted_input(monkeypatch):
    """Factory: feed input() from a script. Exception instances are raised; EOF after the end."""

    def install(*lines):
        remaining = iter(lines)

        def fake_input(prompt=""):
            item = next(remaining, EOFError())
            if isinstance(item, BaseException):
                raise item
            return item

        monkeypatch.setattr("builtins.input", fake_input)

    return install


def test_chat_uses_thread_id_from_first_argument(chat_module, scripted_input, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["chat.py", "caller-42"])
    scripted_input()

    chat_module.main()

    assert capsys.readouterr().out.startswith("Phone agent chat (thread 'caller-42').")


def test_chat_defaults_thread_id_to_local(chat_module, scripted_input, capsys):
    scripted_input()

    chat_module.main()

    assert capsys.readouterr().out.startswith(BANNER_LOCAL)


def test_chat_prints_agent_reply(chat_module, scripted_input, scripted_model, capsys):
    scripted_model("We open at nine.")
    scripted_input("When do you open?")

    chat_module.main()

    assert "Agent: We open at nine.\n" in capsys.readouterr().out


def test_chat_strips_whitespace_before_sending(chat_module, scripted_input, scripted_model):
    model = scripted_model("Hello")
    scripted_input("   Hi there   ")

    chat_module.main()

    assert as_pairs(model.calls[0][1:]) == [("human", "Hi there")]


@pytest.mark.parametrize("quit_word", ["quit", "exit", "q", "QUIT", "Exit", "  q  "])
def test_chat_quit_word_ends_loop_before_next_input(
    chat_module, scripted_input, scripted_model, quit_word
):
    model = scripted_model("should never be used")
    scripted_input(quit_word, "Hello?")

    chat_module.main()

    assert model.calls == []


@pytest.mark.parametrize("blank", ["", "   ", "\t"])
def test_chat_blank_input_is_skipped_without_calling_model(
    chat_module, scripted_input, scripted_model, blank
):
    model = scripted_model("should never be used")
    scripted_input(blank)

    chat_module.main()

    assert model.calls == []


def test_chat_continues_after_blank_input(chat_module, scripted_input, scripted_model):
    model = scripted_model("Hello")
    scripted_input("", "Hi")

    chat_module.main()

    assert as_pairs(model.calls[0][1:]) == [("human", "Hi")]


@pytest.mark.parametrize("interrupt", [EOFError(), KeyboardInterrupt()], ids=["eof", "ctrl-c"])
def test_chat_end_of_input_or_ctrl_c_exits_with_newline(chat_module, scripted_input, interrupt, capsys):
    scripted_input(interrupt)

    chat_module.main()

    assert capsys.readouterr().out == BANNER_LOCAL + "\n"


def test_chat_remembers_earlier_turns_within_session(chat_module, scripted_input, scripted_model):
    model = scripted_model("Hi Ana.", "Your name is Ana.")
    scripted_input("My name is Ana.", "What is my name?")

    chat_module.main()

    assert as_pairs(model.calls[1][1:]) == [
        ("human", "My name is Ana."),
        ("ai", "Hi Ana."),
        ("human", "What is my name?"),
    ]
