"""A LangChain `BaseChatMessageHistory` backed by a widemem store.

Messages are stored verbatim, not run through fact extraction: LangChain
expects the literal history back, in order, so `add_messages` writes each
message as its own memory (via `import_json`, which stores content as given)
with `run_id` set to the session id and the full serialized message in the
memory's `metadata`. The searchable `content` is the message text, so a
session's turns are also findable through `WideMemory.search`.

YMYL extraction and decay scoring do not apply to these rows: nothing is
extracted from them, and their order comes from a sequence number in
`metadata`, never from a recency score.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Optional, Sequence

try:
    from langchain_core.chat_history import BaseChatMessageHistory
    from langchain_core.messages import BaseMessage, message_to_dict, messages_from_dict
except ImportError as exc:  # pragma: no cover - exercised by the extra being absent
    raise ImportError('LangChain is not installed. Install it with: pip install "widemem-ai[langchain]"') from exc

from widemem.core.memory import WideMemory

# Marks a memory row as one chat-history turn, so `messages` and `clear`
# never touch facts that happen to share the session's run_id.
_MARKER = "langchain_chat_history"

# `import_json` refuses content longer than this. The full message lives in
# metadata, so only the searchable text is capped, never the history itself.
_MAX_CONTENT = 50_000


class WidememMessageHistory(BaseChatMessageHistory):
    """Conversation history for one session, stored in widemem.

        history = WidememMessageHistory(session_id="thread_42", memory=memory)
        chain_with_history = RunnableWithMessageHistory(chain, lambda _: history)

    `session_id` maps to widemem's `run_id`. Pass `user_id` (and optionally
    `agent_id`) to scope the session to one owner: two users can then reuse
    the same session id without seeing each other's turns. Without a
    `memory`, a default `WideMemory` is created.
    """

    def __init__(
        self,
        session_id: str,
        memory: Optional[WideMemory] = None,
        user_id: Optional[str] = None,
        agent_id: Optional[str] = None,
    ) -> None:
        if not session_id:
            raise ValueError("session_id must not be empty")
        self.session_id = session_id
        self.memory = memory if memory is not None else WideMemory()
        self.user_id = user_id
        self.agent_id = agent_id

    # -- storage ---------------------------------------------------------
    def _records(self) -> list[dict[str, Any]]:
        exported = json.loads(self.memory.export_json(user_id=self.user_id, agent_id=self.agent_id))
        records = [
            record
            for record in exported.get("memories", [])
            if record.get("run_id") == self.session_id
            and record.get("user_id") == self.user_id
            and record.get("agent_id") == self.agent_id
            and isinstance(record.get("metadata"), dict)
            and record["metadata"].get(_MARKER)
        ]
        records.sort(key=lambda r: (r["metadata"].get("seq", 0), r.get("created_at") or ""))
        return records

    @staticmethod
    def _searchable_text(message: BaseMessage) -> str:
        if isinstance(message.content, str) and message.content.strip():
            return message.content[:_MAX_CONTENT]
        # Tool-call-only and multimodal turns have no plain text to embed.
        # The placeholder keeps the row importable; the real payload is in
        # metadata and round-trips exactly.
        return f"[{message.type} message]"

    def add_messages(self, messages: Sequence[BaseMessage]) -> None:
        if not messages:
            return
        existing = self._records()
        seq = max((r["metadata"].get("seq", -1) for r in existing), default=-1) + 1
        now = datetime.now(timezone.utc)
        rows = []
        for offset, message in enumerate(messages):
            rows.append(
                {
                    "id": f"lc-{uuid.uuid4()}",
                    "content": self._searchable_text(message),
                    "user_id": self.user_id,
                    "agent_id": self.agent_id,
                    "run_id": self.session_id,
                    # Stagger timestamps so created_at order matches seq
                    # order even for readers that ignore metadata.
                    "created_at": (now + timedelta(microseconds=offset)).isoformat(),
                    "metadata": {
                        _MARKER: True,
                        "seq": seq + offset,
                        "message": message_to_dict(message),
                    },
                }
            )
        imported = self.memory.import_json(json.dumps({"memories": rows}))
        if imported != len(rows):
            raise RuntimeError(
                f"stored {imported} of {len(rows)} chat messages for session {self.session_id!r}; the history would be incomplete"
            )

    @property
    def messages(self) -> list[BaseMessage]:  # type: ignore[override]
        return messages_from_dict([record["metadata"]["message"] for record in self._records()])

    def clear(self) -> None:
        for record in self._records():
            self.memory.delete(record["id"])

    # -- async ------------------------------------------------------------
    # The store is synchronous and does real work (embedding on write, a
    # full export scan on read), so the async variants run it in a thread
    # rather than stalling the event loop, as the retriever adapter does.
    async def aadd_messages(self, messages: Sequence[BaseMessage]) -> None:
        await asyncio.to_thread(self.add_messages, messages)

    async def aget_messages(self) -> list[BaseMessage]:
        return await asyncio.to_thread(lambda: self.messages)

    async def aclear(self) -> None:
        await asyncio.to_thread(self.clear)
