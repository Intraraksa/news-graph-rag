# Unit test report

**Date:** 2026-11-11
**Result:** 57 passed, 0 failed, 13 warnings in 0.12s

```
.venv/Scripts/python -m pytest -q
57 passed, 13 warnings in 0.12s
```

None of the tests call AWS Bedrock or read `.env`. No source code under `my_agent/` or in `chat.py` was changed. The suite also passes when each file runs alone and when files run in reverse order.

## How to run

```bash
.venv/Scripts/python -m pip install -r requirements-dev.txt
.venv/Scripts/python -m pytest -v
```

## Files added

| File | Purpose |
|---|---|
| `requirements-dev.txt` | Pins `pytest==9.2.0`. |
| `pytest.ini` | Sets `testpaths = tests` and `pythonpath = .`. Registers the `integration` marker, which is excluded by default (`-m "not integration"`), and enables `--strict-markers`. |
| `tests/__init__.py` | Makes `tests` a package so `tests.fakes` can be imported. |
| `tests/fakes.py` | `ScriptedChatModel` replaces Bedrock: it records each `invoke` input and replies from a script of text, `AIMessage`s or exceptions. Also has the helpers `as_pairs` and `alternating_history`. |
| `tests/conftest.py` | An autouse guard fails any test that builds a real `ChatBedrockConverse` and clears the `get_model` cache around every test. Also provides the `scripted_model` factory and a fresh `InMemorySaver` per test (`saver`). |
| `tests/test_*.py` | The five test modules listed below. |

## Coverage by module

### `tests/test_nodes.py` (25 tests): `my_agent/utils/nodes.py`

| Area | What is checked |
|---|---|
| `chatbot` input | The system prompt goes first and the history follows in its original order. An empty history sends only the system prompt. A 200-message history is passed through unchanged. |
| `chatbot` output | It returns exactly `{"messages": [reply]}` and calls the model once per turn. |
| `chatbot` failure | A model exception reaches the caller. |
| `get_model` config | It uses `BEDROCK_MODEL_ID` and `AWS_DEFAULT_REGION` from the environment. Without them it falls back to `us.amazon.nova-micro-v1:0` and `us-east-1`. It sets `max_tokens=1024`. |
| `get_model` caching | It returns the same instance on repeat calls and builds the client only once. |
| `SYSTEM_PROMPT` | It mentions short replies, no markdown, being spoken and no emojis. It contains no markdown characters and is under 600 characters. |

### `tests/test_agent_graph.py` (7 tests): `my_agent/agent.py`

- The topology is exactly `START → chatbot → END`.
- `build_graph` attaches the checkpointer it is given, and the exported `graph` has none.
- `invoke` returns the human message followed by the AI reply, and the system prompt is not stored in the state.
- A model exception comes out of `graph.invoke` unchanged.

### `tests/test_memory.py` (4 tests): conversation memory

- Within one `thread_id`, the model sees earlier turns and the state keeps all of them in order.
- A different `thread_id` does not see another thread's history.
- Without a checkpointer, nothing is remembered between calls.

### `tests/test_tools.py` (4 tests): `my_agent/utils/tools.py`

- `example_tool` has the name `example_tool` and takes a single `query` argument.
- It echoes the query in its no-op result.
- `TOOLS == [example_tool]`.

### `tests/test_chat_cli.py` (17 tests): `chat.py`

These tests import `chat` fresh with `load_dotenv` patched out, give it scripted input, and run the real graph against the fake model.

- The thread id comes from `argv[1]` and defaults to `local`.
- The agent's reply is printed and input whitespace is trimmed.
- `quit`, `exit` and `q` end the loop in any letter case and with surrounding whitespace.
- Blank input is skipped without calling the model, and the loop carries on afterwards.
- EOF and Ctrl-C at the prompt exit cleanly with a newline.
- Turns within one session are remembered.

## Findings

No source bugs were found. Things worth knowing:

1. **Model errors are not handled.** Bedrock errors such as throttling travel out of `chatbot` and `graph.invoke`, and `chat.py` does not catch them, so one failed call ends the CLI with a traceback. The tests check that the error propagates. Whether that should change is a design decision.
2. **Empty history is not guarded.** With an empty `messages` list, the model receives only the system prompt. Bedrock Converse probably rejects that, but nobody checked against the real API.
3. **`get_model` ignores environment changes after the first call** because of `lru_cache`. Switching `BEDROCK_MODEL_ID` while the app is running needs `get_model.cache_clear()`.
4. **The 13 warnings come from a dependency, not this project.** They are `DeprecationWarning`s from `langsmith` (`asyncio.iscoroutinefunction` will be removed in Python 3.16).

## Not covered

- **Real Bedrock calls and reply quality.** The `integration` marker is ready for opt-in tests later.
- **`langgraph.json` and `langgraph dev` server wiring.**
- **RAG/retrieval and telephony,** which are not built yet.
- **Two paths in `chat.py`:**
  - the `__main__` entry point
  - a Ctrl-C pressed during a model call; only Ctrl-C at the prompt is tested.
