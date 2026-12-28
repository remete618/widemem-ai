"""The LangChain chat-history adapter, exercised through LangChain's interface.

The contract under test is literal round-tripping: what a chain puts in is
what it gets back, in order, per session. Fact extraction would rewrite or
drop turns, so these tests would fail against a history built on `add()`.
"""

from __future__ import annotations

import json
import tempfile

import numpy as np
import pytest

pytest.importorskip("langchain_core", reason="langchain extra not installed")

from langchain_core.messages import (  # noqa: E402
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

from widemem.core.memory import WideMemory  # noqa: E402
from widemem.core.types import (  # noqa: E402
    EmbeddingConfig,
    LLMConfig,
    MemoryConfig,
    VectorStoreConfig,
)
from widemem.integrations.langchain import WidememMessageHistory  # noqa: E402
from widemem.providers.embeddings.base import BaseEmbedder  # noqa: E402
from widemem.providers.llm.base import BaseLLM  # noqa: E402


class StubLLM(BaseLLM):
    def __init__(self) -> None:
        super().__init__(LLMConfig())

    def _generate(self, prompt: str, system: str | None = None) -> str:
        return "{}"

    def _generate_json(self, prompt: str, system: str | None = None) -> dict:
        return {}


class StubEmbedder(BaseEmbedder):
    def __init__(self, dimensions: int = 32) -> None:
        super().__init__(EmbeddingConfig(dimensions=dimensions), max_retries=1, retry_delay=0)

    def _embed(self, text: str) -> list[float]:
        rng = np.random.RandomState(abs(hash(text)) % 2**31)
        vec = rng.randn(self.config.dimensions).astype(np.float32)
        return (vec / np.linalg.norm(vec)).tolist()

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]


@pytest.fixture
def memory():
    with tempfile.TemporaryDirectory() as d:
        config = MemoryConfig(
            embedding=EmbeddingConfig(dimensions=32),
            vector_store=VectorStoreConfig(path=f"{d}/vectors"),
            history_db_path=f"{d}/history.db",
            enable_hierarchy=False,
        )
        m = WideMemory(config=config, llm=StubLLM(), embedder=StubEmbedder(32))
        yield m
        m.close()


def test_an_empty_session_has_no_messages(memory):
    assert WidememMessageHistory(session_id="s1", memory=memory).messages == []


def test_messages_round_trip_in_order(memory):
    history = WidememMessageHistory(session_id="s1", memory=memory)
    history.add_messages(
        [
            SystemMessage(content="be brief"),
            HumanMessage(content="where do I live?"),
            AIMessage(content="Vienna"),
        ]
    )
    history.add_messages([HumanMessage(content="and my job?")])

    got = history.messages
    assert [type(m).__name__ for m in got] == [
        "SystemMessage",
        "HumanMessage",
        "AIMessage",
        "HumanMessage",
    ]
    assert [m.content for m in got] == [
        "be brief",
        "where do I live?",
        "Vienna",
        "and my job?",
    ]


def test_metadata_tool_calls_and_ids_survive(memory):
    history = WidememMessageHistory(session_id="s1", memory=memory)
    history.add_messages(
        [
            AIMessage(
                content="",
                id="ai-1",
                additional_kwargs={"refusal": None},
                tool_calls=[{"name": "lookup", "args": {"q": "vienna"}, "id": "t1", "type": "tool_call"}],
            ),
            ToolMessage(content="Vienna, AT", tool_call_id="t1", name="lookup"),
        ]
    )

    ai, tool = history.messages
    assert ai.id == "ai-1"
    assert ai.tool_calls[0]["name"] == "lookup"
    assert ai.tool_calls[0]["args"] == {"q": "vienna"}
    assert tool.tool_call_id == "t1"
    assert tool.name == "lookup"


def test_sessions_do_not_leak_into_each_other(memory):
    a = WidememMessageHistory(session_id="a", memory=memory)
    b = WidememMessageHistory(session_id="b", memory=memory)
    a.add_messages([HumanMessage(content="for a")])
    b.add_messages([HumanMessage(content="for b")])

    assert [m.content for m in a.messages] == ["for a"]
    assert [m.content for m in b.messages] == ["for b"]


def test_the_same_session_id_is_scoped_by_user(memory):
    alice = WidememMessageHistory(session_id="s", memory=memory, user_id="alice")
    bob = WidememMessageHistory(session_id="s", memory=memory, user_id="bob")
    alice.add_messages([HumanMessage(content="alice turn")])
    bob.add_messages([HumanMessage(content="bob turn")])

    assert [m.content for m in alice.messages] == ["alice turn"]
    assert [m.content for m in bob.messages] == ["bob turn"]


def test_clear_only_clears_its_own_session(memory):
    a = WidememMessageHistory(session_id="a", memory=memory)
    b = WidememMessageHistory(session_id="b", memory=memory)
    a.add_messages([HumanMessage(content="for a")])
    b.add_messages([HumanMessage(content="for b")])

    a.clear()

    assert a.messages == []
    assert [m.content for m in b.messages] == ["for b"]
    # The session is reusable after clearing, with order restarting cleanly.
    a.add_messages([HumanMessage(content="again")])
    assert [m.content for m in a.messages] == ["again"]


def test_unicode_and_very_long_messages_survive(memory):
    long_text = "ist in Wien geboren, spricht Deutsch, 好的 " * 3000  # > 50k chars
    history = WidememMessageHistory(session_id="s1", memory=memory)
    history.add_messages([HumanMessage(content=long_text)])

    assert history.messages[0].content == long_text


def test_a_new_instance_reads_the_same_session(memory):
    WidememMessageHistory(session_id="s1", memory=memory).add_messages([HumanMessage(content="remember this")])

    reopened = WidememMessageHistory(session_id="s1", memory=memory)
    assert [m.content for m in reopened.messages] == ["remember this"]


def test_facts_sharing_the_run_id_are_not_history(memory):
    memory.import_json(
        json.dumps(
            {
                "memories": [
                    {"id": "fact1", "content": "lives in Vienna", "run_id": "s1"},
                ]
            }
        )
    )
    history = WidememMessageHistory(session_id="s1", memory=memory)
    history.add_messages([HumanMessage(content="hi")])

    assert [m.content for m in history.messages] == ["hi"]
    history.clear()
    assert memory.get("fact1") is not None, "clear() deleted a fact, not just history"


def test_imported_metadata_round_trips_through_export_and_get(memory):
    memory.import_json(
        json.dumps(
            {
                "memories": [
                    {"id": "m1", "content": "hello", "metadata": {"source": "test", "n": 1}},
                ]
            }
        )
    )

    exported = json.loads(memory.export_json())["memories"]
    assert exported[0]["metadata"] == {"source": "test", "n": 1}
    assert memory.get("m1").metadata == {"source": "test", "n": 1}


async def test_the_async_variants_match_the_sync_ones(memory):
    history = WidememMessageHistory(session_id="s1", memory=memory)
    await history.aadd_messages([HumanMessage(content="async hi")])

    assert [m.content for m in await history.aget_messages()] == ["async hi"]
    await history.aclear()
    assert await history.aget_messages() == []


def test_it_is_a_real_langchain_history(memory):
    from langchain_core.chat_history import BaseChatMessageHistory

    assert isinstance(WidememMessageHistory(session_id="s1", memory=memory), BaseChatMessageHistory)


def test_it_drives_a_runnable_with_message_history(memory):
    """The chain-facing path: history is loaded before, and saved after, a run."""
    from langchain_core.runnables import RunnableLambda
    from langchain_core.runnables.history import RunnableWithMessageHistory

    seen_lengths = []

    def echo(messages):
        seen_lengths.append(len(messages))
        return AIMessage(content=f"heard: {messages[-1].content}")

    store = {}

    def get_history(session_id):
        return store.setdefault(session_id, WidememMessageHistory(session_id=session_id, memory=memory))

    chain = RunnableWithMessageHistory(RunnableLambda(echo), get_history)
    config = {"configurable": {"session_id": "thread_42"}}

    assert chain.invoke([HumanMessage(content="one")], config=config).content == "heard: one"
    assert chain.invoke([HumanMessage(content="two")], config=config).content == "heard: two"

    # Second run saw the first exchange (2 turns) plus its own input.
    assert seen_lengths == [1, 3]
    assert [m.content for m in get_history("thread_42").messages] == [
        "one",
        "heard: one",
        "two",
        "heard: two",
    ]


def test_an_empty_session_id_is_refused(memory):
    with pytest.raises(ValueError):
        WidememMessageHistory(session_id="", memory=memory)
