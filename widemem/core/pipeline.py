from __future__ import annotations

import logging
from datetime import datetime
from typing import Any, Callable, List, Optional

from widemem.conflict.batch_resolver import BatchConflictResolver
from widemem.core._time import as_utc
from widemem.core.types import (
    ActionItem,
    Fact,
    Memory,
    MemoryAction,
    MemorySearchResult,
    MemoryTier,
    YMYLConfig,
)
from widemem.extraction.base import BaseExtractor
from widemem.extraction.entities import extract_entities
from widemem.providers.embeddings.base import BaseEmbedder
from widemem.retrieval.active import ActiveRetrieval, Clarification
from widemem.scoring.ymyl import is_ymyl_strong
from widemem.storage.history import HistoryStore
from widemem.storage.vector.base import BaseVectorStore
from widemem.utils.hashing import content_hash

logger = logging.getLogger(__name__)


def _parse_stored_dt(metadata: dict, key: str) -> Optional[datetime]:
    raw = metadata.get(key)
    if not raw:
        return None
    try:
        return as_utc(datetime.fromisoformat(raw))
    except (ValueError, TypeError):
        return None


def _parse_stored_created_at(metadata: dict) -> Optional[datetime]:
    return _parse_stored_dt(metadata, "created_at")


class AddResult:
    __slots__ = ("memories", "clarifications")

    def __init__(
        self,
        memories: List[Memory],
        clarifications: Optional[List[Clarification]] = None,
    ) -> None:
        self.memories = memories
        self.clarifications = clarifications or []

    @property
    def has_clarifications(self) -> bool:
        return len(self.clarifications) > 0


class MemoryPipeline:
    def __init__(
        self,
        extractor: BaseExtractor,
        resolver: BatchConflictResolver,
        embedder: BaseEmbedder,
        vector_store: BaseVectorStore,
        history: HistoryStore,
        active_retrieval: Optional[ActiveRetrieval] = None,
        ymyl_active_retrieval: Optional[ActiveRetrieval] = None,
        ymyl_config: Optional[YMYLConfig] = None,
        enable_entity_index: bool = False,
        enable_fact_consolidation: bool = False,
    ) -> None:
        self.enable_entity_index = enable_entity_index
        self.enable_fact_consolidation = enable_fact_consolidation
        self.extractor = extractor
        self.resolver = resolver
        self.embedder = embedder
        self.vector_store = vector_store
        self.history = history
        self.active_retrieval = active_retrieval
        self.ymyl_active_retrieval = ymyl_active_retrieval
        self.ymyl_config = ymyl_config or YMYLConfig()
        self.stats = {"added": 0, "updated": 0, "deleted": 0, "skipped": 0, "deduped": 0}

    def process(
        self,
        text: str,
        user_id: Optional[str] = None,
        agent_id: Optional[str] = None,
        run_id: Optional[str] = None,
        event_time: Optional[datetime] = None,
        on_clarification: Optional[Callable[[List[Clarification]], Optional[List[str]]]] = None,
    ) -> AddResult:
        facts = self.extractor.extract(text)
        if not facts:
            return AddResult(memories=[])

        existing, linked_by_fact = self._find_existing(facts, user_id=user_id, agent_id=agent_id)

        clarifications: List[Clarification] = []
        active = self.active_retrieval
        if not active and self.ymyl_active_retrieval and self.ymyl_config.enabled:
            has_ymyl_fact = any(
                f.ymyl_category is not None or is_ymyl_strong(f.content, self.ymyl_config)
                for f in facts
            )
            if has_ymyl_fact:
                active = self.ymyl_active_retrieval

        if active and existing:
            clarifications = active.detect_conflicts(facts, existing)

            if clarifications and on_clarification:
                responses = on_clarification(clarifications)
                if responses is None:
                    return AddResult(memories=[], clarifications=clarifications)

        linked_memories = linked_by_fact if self.enable_fact_consolidation else None
        actions = self.resolver.resolve(facts, existing, linked_memories)
        existing_hashes = {
            m.memory.metadata.get("content_hash") or content_hash(m.memory.content)
            for m in existing
        }
        memories = self._execute_actions(
            actions, user_id=user_id, agent_id=agent_id, run_id=run_id,
            event_time=event_time, existing_hashes=existing_hashes,
        )
        return AddResult(memories=memories, clarifications=clarifications)

    def _find_existing(
        self,
        facts: list[Fact],
        user_id: Optional[str] = None,
        agent_id: Optional[str] = None,
    ) -> tuple[list[MemorySearchResult], list[list[MemorySearchResult]]]:
        all_results: dict[str, MemorySearchResult] = {}
        linked_by_fact: list[list[MemorySearchResult]] = []

        embeddings = self.embedder.embed_batch([f.content for f in facts])

        # Only a concrete value goes to the store: a None filter means
        # "IS NULL", which pgvector renders as `= NULL` (never true) and
        # qdrant cannot express as a MatchValue. Scope for the unscoped
        # case is enforced below instead, which behaves the same on every
        # backend. Candidates here become UPDATE and DELETE targets, so
        # this filtering is a trust boundary, not an optimisation.
        filters: dict[str, str] = {}
        if user_id:
            filters["user_id"] = user_id
        if agent_id:
            filters["agent_id"] = agent_id

        for embedding in embeddings:
            results = self.vector_store.search(
                vector=embedding,
                top_k=5,
                filters=filters or None,
            )
            fact_results: list[MemorySearchResult] = []
            seen_ids: set[str] = set()
            for id, score, metadata in results:
                if id in seen_ids:
                    continue
                if metadata.get("user_id") != user_id:
                    continue
                if agent_id and metadata.get("agent_id") != agent_id:
                    continue
                seen_ids.add(id)
                result = MemorySearchResult(
                    memory=Memory(
                        id=id,
                        content=metadata.get("content", ""),
                        user_id=metadata.get("user_id"),
                        agent_id=metadata.get("agent_id"),
                        importance=metadata.get("importance", 5.0),
                    ),
                    similarity_score=score,
                )
                fact_results.append(result)
                if id not in all_results:
                    all_results[id] = result
            linked_by_fact.append(fact_results)

        return list(all_results.values()), linked_by_fact

    def _hash_exists(self, hash_val: str, existing_hashes: set) -> bool:
        return hash_val in existing_hashes

    def _execute_actions(
        self,
        actions: list[ActionItem],
        user_id: Optional[str] = None,
        agent_id: Optional[str] = None,
        run_id: Optional[str] = None,
        event_time: Optional[datetime] = None,
        existing_hashes: Optional[set] = None,
    ) -> list[Memory]:
        existing_hashes = existing_hashes or set()
        results = []

        for action in actions:
            act = action.action
            if act == MemoryAction.NONE and not action.target_id:
                # A skip must name the memory that covers the fact; otherwise
                # the fact would silently vanish. Store it instead.
                logger.warning(
                    "Resolver returned NONE without a covering memory; storing fact as ADD"
                )
                act = MemoryAction.ADD

            if act == MemoryAction.ADD:
                new_hash = content_hash(action.fact)
                if self._hash_exists(new_hash, existing_hashes):
                    self.stats["deduped"] += 1
                    continue

                memory = Memory(
                    content=action.fact,
                    user_id=user_id,
                    agent_id=agent_id,
                    run_id=run_id,
                    importance=action.importance,
                    content_hash=new_hash,
                    ymyl_category=action.ymyl_category,
                    event_time=event_time,
                    entities=extract_entities(action.fact) if self.enable_entity_index else [],
                )
                embedding = self.embedder.embed(action.fact)
                self.vector_store.insert(
                    id=memory.id,
                    vector=embedding,
                    metadata=self._memory_to_metadata(memory),
                )
                existing_hashes.add(new_hash)
                self.history.log(memory.id, MemoryAction.ADD, new_content=action.fact)
                self.stats["added"] += 1
                results.append(memory)

            elif act == MemoryAction.UPDATE and action.target_id:
                existing = self.vector_store.get(action.target_id)
                if not existing or not self._in_scope(existing[1], user_id, action.target_id, agent_id):
                    self.stats["skipped"] += 1
                    continue

                stored = existing[1]
                old_content = stored.get("content")
                preserved_created_at = _parse_stored_created_at(stored)

                new_hash = content_hash(action.fact)
                if stored.get("content_hash") == new_hash:
                    self.stats["deduped"] += 1
                    continue

                # Rebuilding the Memory from the action alone dropped every
                # field the action does not carry. Ownership and tier come
                # from the stored row; the rest fall back to it.
                memory = Memory(
                    id=action.target_id,
                    content=action.fact,
                    user_id=stored.get("user_id"),
                    agent_id=stored.get("agent_id"),
                    run_id=run_id or stored.get("run_id"),
                    tier=MemoryTier(stored.get("tier", MemoryTier.FACT.value)),
                    importance=action.importance,
                    content_hash=new_hash,
                    ymyl_category=action.ymyl_category or stored.get("ymyl_category"),
                    event_time=event_time or _parse_stored_dt(stored, "event_time"),
                    entities=extract_entities(action.fact) if self.enable_entity_index else [],
                )
                # An update changes content, not when the memory was first
                # learned. Keep the original created_at so TTL and recency
                # decay don't treat the memory as newly created; updated_at
                # (default-factory now) records the edit.
                if preserved_created_at is not None:
                    memory.created_at = preserved_created_at
                embedding = self.embedder.embed(action.fact)
                self.vector_store.update(
                    id=action.target_id,
                    vector=embedding,
                    metadata=self._memory_to_metadata(memory),
                )
                self.history.log(
                    action.target_id, MemoryAction.UPDATE,
                    old_content=old_content, new_content=action.fact,
                )
                self.stats["updated"] += 1
                results.append(memory)

            elif act == MemoryAction.DELETE and action.target_id:
                existing = self.vector_store.get(action.target_id)
                if not existing or not self._in_scope(existing[1], user_id, action.target_id, agent_id):
                    self.stats["skipped"] += 1
                    continue

                old_content = existing[1].get("content")
                self.vector_store.delete(action.target_id)
                self.history.log(
                    action.target_id, MemoryAction.DELETE,
                    old_content=old_content,
                )
                self.stats["deleted"] += 1

            elif act == MemoryAction.NONE and action.target_id:
                # Explicit, justified skip: the resolver named the memory that
                # already covers this fact. Audit it so the skipped fact is
                # traceable instead of silently dropped.
                existing = self.vector_store.get(action.target_id)
                covering_content = existing[1].get("content") if existing else None
                self.history.log(
                    action.target_id, MemoryAction.NONE,
                    old_content=covering_content, new_content=action.fact,
                )
                self.stats["skipped"] += 1

        return results

    @staticmethod
    def _in_scope(
        metadata: dict,
        user_id: Optional[str],
        target_id: str,
        agent_id: Optional[str] = None,
    ) -> bool:
        """A write may only touch a row owned by the caller's scope.

        The resolver picks targets from an LLM response, so this is the
        last barrier before a destructive write. It refuses rather than
        re-scoping: silently rewriting the owner would hide the memory
        from its owner's own filtered search.

        user_id must always match. agent_id is only enforced when the
        caller supplies one, mirroring how _find_existing filters, so an
        unscoped agent still sees the user's whole history.
        """
        if metadata.get("user_id") != user_id:
            logger.warning(
                "Refusing cross-scope write to memory %s: owned by another user", target_id
            )
            return False
        if agent_id and metadata.get("agent_id") != agent_id:
            logger.warning(
                "Refusing cross-scope write to memory %s: owned by another agent", target_id
            )
            return False
        return True

    def _memory_to_metadata(self, memory: Memory) -> dict:
        meta: dict[str, Any] = {
            "content": memory.content,
            "user_id": memory.user_id,
            "agent_id": memory.agent_id,
            "run_id": memory.run_id,
            "tier": memory.tier.value,
            "importance": memory.importance,
            "content_hash": memory.content_hash,
            "created_at": memory.created_at.isoformat(),
            "updated_at": memory.updated_at.isoformat(),
        }
        if memory.ymyl_category:
            meta["ymyl_category"] = memory.ymyl_category
        if memory.event_time:
            meta["event_time"] = memory.event_time.isoformat()
        if memory.entities:
            meta["entities"] = memory.entities
        if memory.metadata:
            meta["metadata"] = memory.metadata
        return meta
