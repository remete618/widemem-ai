"""Use widemem as the conversation-history backend for a LangChain chain.

    pip install "widemem-ai[langchain,local]"
    ollama pull llama3.1:8b
    python examples/langchain_chat_history.py

`WidememMessageHistory` is an ordinary LangChain `BaseChatMessageHistory`, so
`RunnableWithMessageHistory` loads the session's turns before each run and
saves the new exchange after it. Turns are stored verbatim (no fact
extraction), scoped by `session_id`, and survive process restarts because
they live in the widemem store. Swap the echo runnable below for a chat model
(e.g. `ChatOllama` or `ChatOpenAI`) to get a real conversation.
"""

from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableLambda
from langchain_core.runnables.history import RunnableWithMessageHistory

from widemem import MemoryConfig, WideMemory
from widemem.integrations.langchain import WidememMessageHistory


def main() -> None:
    memory = WideMemory(config=MemoryConfig())

    def echo(messages):
        return AIMessage(content=f"heard: {messages[-1].content}")

    chain = RunnableWithMessageHistory(
        RunnableLambda(echo),
        lambda session_id: WidememMessageHistory(session_id=session_id, memory=memory, user_id="alice"),
    )
    config = {"configurable": {"session_id": "thread_42"}}

    for text in ("I live in Vienna.", "What did I just tell you?"):
        reply = chain.invoke([HumanMessage(content=text)], config=config)
        print(f"user: {text}\nassistant: {reply.content}\n")

    history = WidememMessageHistory(session_id="thread_42", memory=memory, user_id="alice")
    print("stored history:")
    for message in history.messages:
        print(f"  {message.type}: {message.content}")

    memory.close()


if __name__ == "__main__":
    main()
