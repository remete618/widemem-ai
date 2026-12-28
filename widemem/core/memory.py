from __future__ import annotations

import asyncio
import json
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, AsyncGenerator, Callable, Dict, List, Optional, Tuple

from widemem.conflict.batch_resolver import BatchConflictResolver
from widemem.core._time import as_utc
from widemem.core.pipeline import AddResult, MemoryPipeline
from widemem.core.types import (
    RETRIEVAL_MODE_PRESETS,
    EmbeddingConfig,
    HistoryEntry,
    LLMConfig,
    Memory,
    MemoryAction,
    MemoryConfig,
    MemorySearchResult,
    MemoryTier,
    RetrievalMode,
    ScoringConfig,
    SearchResult,
)
from widemem.extraction.collector import ExtractionCollector, env_enabled
from widemem.extraction.datetime_parse import parse_leading_datetime
from widemem.extraction.entities import extract_entities
from widemem.extraction.llm_extractor import LLMExtractor
from widemem.hierarchy.manager import HierarchyManager
from widemem.hierarchy.query_router import classify_query, route_results
from widemem.hierarchy.summarizer import MemorySummarizer
from widemem.providers.embeddings.base import BaseEmbedder
from widemem.providers.llm.base import BaseLLM
from widemem.retrieval.active import ActiveRetrieval, Clarification
from widemem.retrieval.entity_boost import apply_entity_boost
from widemem.retrieval.temporal import score_and_rank, score_candidate
from widemem.retrieval.temporal_parser import looks_temporal, parse_temporal_hints
from widemem.retrieval.uncertainty import assess_confidence
from widemem.storage.history import HistoryStore
from widemem.storage.vector.base import BaseVectorStore


def _parse_ts_opt(value: Optional[str]) -> Optional[datetime]:
    if not value:
        return None
    try:
        return as_utc(datetime.fromisoformat(value))
    except (ValueError, TypeError):
        return None


def _parse_ts(value: Optional[str], fallback: datetime) -> datetime:
    return _parse_ts_opt(value) or fallback


class WideMemory:
    STREAM_WINDOW_SIZE = 16

    def __init__(
        self,
        config: Optional[MemoryConfig] = None,
        llm: Optional[BaseLLM] = None,
        embedder: Optional[BaseEmbedder] = None,
        vector_store: Optional[BaseVectorStore] = None,
    ) -> None:
        self.config = config or MemoryConfig()

        self.llm = llm or self._create_llm()
        self.embedder = embedder or self._create_embedder()
        self.vector_store = vector_store or self._create_vector_store()
        self._history_store = HistoryStore(self.config.history_db_path)

        collect = self.config.collect_extractions or env_enabled()
        self._collector = (
            ExtractionCollector(self.config.extractions_db_path, enabled=True)
            if collect else None
        )
        collector = self._collector
        extractor = LLMExtractor(
            self.llm,
            collector=collector,
            ymyl_config=self.config.ymyl,
            custom_topics=self.config.topics.custom_topics,
        )
        resolver = BatchConflictResolver(self.llm)
        active = (
            ActiveRetrieval(self.llm, similarity_threshold=self.config.active_retrieval_threshold)
            if self.config.enable_active_retrieval else None
        )

        ymyl_active = None
        if not active and self.config.ymyl.enabled and self.config.ymyl.force_active_retrieval:
            ymyl_active = ActiveRetrieval(
                self.llm, similarity_threshold=self.config.active_retrieval_threshold
            )

        self.pipeline = MemoryPipeline(
            extractor=extractor,
            resolver=resolver,
            embedder=self.embedder,
            vector_store=self.vector_store,
            history=self._history_store,
            active_retrieval=active,
            ymyl_active_retrieval=ymyl_active,
            ymyl_config=self.config.ymyl,
            enable_entity_index=self.config.enable_entity_index,
            enable_fact_consolidation=self.config.enable_fact_consolidation,
        )

        self._hierarchy = HierarchyManager(
            summarizer=MemorySummarizer(self.llm),
            embedder=self.embedder,
            vector_store=self.vector_store,
            history=self._history_store,
        )

    def close(self) -> None:
        self._history_store.close()
        if self._collector:
            self._collector.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    MAX_TEXT_LENGTH = 50_000

    def add(
        self,
        text: str,
        user_id: Optional[str] = None,
        agent_id: Optional[str] = None,
        run_id: Optional[str] = None,
        timestamp: Optional[datetime] = None,
        on_clarification: Optional[Callable[[List[Clarification]], Optional[List[str]]]] = None,
    ) -> AddResult:
        if not text or not text.strip():
            return AddResult(memories=[])
        if len(text) > self.MAX_TEXT_LENGTH:
            raise ValueError(
                f"Text too long ({len(text)} chars). Maximum is {self.MAX_TEXT_LENGTH}."
            )
        event_time = as_utc(timestamp) if timestamp else parse_leading_datetime(text)
        return self.pipeline.process(
            text=text,
            user_id=user_id,
            agent_id=agent_id,
            run_id=run_id,
            event_time=event_time,
            on_clarification=on_clarification,
        )

    def add_batch(
        self,
        texts: List[str],
        user_id: Optional[str] = None,
        agent_id: Optional[str] = None,
        run_id: Optional[str] = None,
        timestamp: Optional[datetime] = None,
    ) -> List[AddResult]:
        results = []
        with self.vector_store.batch_writes():
            for text in texts:
                result = self.add(text, user_id=user_id, agent_id=agent_id, run_id=run_id, timestamp=timestamp)
                results.append(result)
        return results

    def search(
        self,
        query: str,
        user_id: Optional[str] = None,
        agent_id: Optional[str] = None,
        top_k: Optional[int] = None,
        time_after: Optional[datetime] = None,
        time_before: Optional[datetime] = None,
        tier: Optional[MemoryTier] = None,
        mode: Optional[RetrievalMode] = None,
        explain: bool = False,
    ):
        """Search memory. Returns a SearchResult (list-like) normally.

        With explain=True, returns a RetrievalExplanation trust verdict
        instead: answerable, confidence, requires_review, reason, and per-memory
        score provenance, so an agent can decide whether the memory is safe to
        use in an answer.
        """
        final = self._search_ranked(
            query=query,
            user_id=user_id,
            agent_id=agent_id,
            top_k=top_k,
            time_after=time_after,
            time_before=time_before,
            tier=tier,
            mode=mode,
        )
        model = getattr(getattr(self.embedder, "config", None), "model", None)
        confidence = assess_confidence(final, model)
        if explain:
            from widemem.retrieval.explain import build_explanation
            return build_explanation(final, confidence)
        return SearchResult(results=final, confidence=confidence)

    async def search_stream(
        self,
        query: str,
        user_id: Optional[str] = None,
        agent_id: Optional[str] = None,
        top_k: Optional[int] = None,
        time_after: Optional[datetime] = None,
        time_before: Optional[datetime] = None,
        tier: Optional[MemoryTier] = None,
        mode: Optional[RetrievalMode] = None,
    ) -> AsyncGenerator[MemorySearchResult, None]:
        """Yield search results one at a time with approximate ranking.

        Contract:
            - `search_stream` is optimized for low time-to-first-result.
            - Ordering is approximate and may differ from `search()`.
            - Full-pool hierarchy routing and two-pass similarity rerank are skipped.
            - Use `search()` when ranking fidelity matters.

        Example:
            >>> async for result in memory.search_stream("where does alice live", user_id="alice"):
            ...     print(result.memory.content)
        """
        # Resolve retrieval preset: per-query mode > config mode > defaults
        preset = self.config.get_retrieval_preset()
        if mode is not None:
            preset = dict(RETRIEVAL_MODE_PRESETS[mode])
        effective_top_k = min(top_k or preset["top_k"], 1000)

        # Auto-parse temporal hints when enabled and explicit hard filters were
        # not provided. Parsed range is used only as a soft boost.
        temporal_boost_window: Optional[tuple] = None
        if (
            self.config.parse_temporal_hints
            and time_after is None
            and time_before is None
            and looks_temporal(query)
        ):
            parsed_after, parsed_before = parse_temporal_hints(query)
            if parsed_after is not None or parsed_before is not None:
                temporal_boost_window = (parsed_after, parsed_before)

        filters: Dict[str, Any] = {}
        if user_id:
            filters["user_id"] = user_id
        if agent_id:
            filters["agent_id"] = agent_id
        if tier:
            filters["tier"] = tier.value

        scoring_config, sim_first = self._adapt_scoring(query, self.config.scoring)
        fetch_multiplier = preset["fetch_k_multiplier"] if sim_first else 3
        fetch_k = effective_top_k * fetch_multiplier
        topic_weights = self.config.topics.weights or None
        ymyl_config = self.config.ymyl if self.config.ymyl.enabled else None

        queue: asyncio.Queue[object] = asyncio.Queue()
        stop_event = asyncio.Event()
        stream_end = object()
        loop = asyncio.get_running_loop()

        def _producer() -> None:
            try:
                embedding = self.embedder.embed(query)
                search_results, now = self._collect_search_candidates(
                    query=query,
                    embedding=embedding,
                    fetch_k=fetch_k,
                    filters=filters or None,
                    stop_event=stop_event,
                )
                stream_batch: list[MemorySearchResult] = []
                for result in search_results:
                    if stop_event.is_set():
                        return
                    scored = score_candidate(
                        result=result,
                        config=scoring_config,
                        now=now,
                        time_after=time_after,
                        time_before=time_before,
                        topic_weights=topic_weights,
                        ymyl_config=ymyl_config,
                        temporal_boost_window=temporal_boost_window,
                    )
                    if scored is None:
                        continue
                    stream_batch.append(scored)

                    if len(stream_batch) >= self.STREAM_WINDOW_SIZE:
                        stream_batch.sort(key=lambda r: r.final_score, reverse=True)
                        for item in stream_batch:
                            if stop_event.is_set():
                                return
                            loop.call_soon_threadsafe(queue.put_nowait, item)
                        stream_batch.clear()

                if stream_batch and not stop_event.is_set():
                    stream_batch.sort(key=lambda r: r.final_score, reverse=True)
                    for item in stream_batch:
                        if stop_event.is_set():
                            return
                        loop.call_soon_threadsafe(queue.put_nowait, item)
            except Exception as exc:  # pragma: no cover - exercised via caller
                loop.call_soon_threadsafe(queue.put_nowait, exc)
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, stream_end)

        producer_task = asyncio.create_task(asyncio.to_thread(_producer))
        emitted = 0
        try:
            while emitted < effective_top_k:
                item = await queue.get()
                if item is stream_end:
                    break
                if isinstance(item, Exception):
                    raise item
                emitted += 1
                yield item  # type: ignore[misc]
        finally:
            stop_event.set()
            await producer_task

    def _search_ranked(
        self,
        query: str,
        user_id: Optional[str] = None,
        agent_id: Optional[str] = None,
        top_k: Optional[int] = None,
        time_after: Optional[datetime] = None,
        time_before: Optional[datetime] = None,
        tier: Optional[MemoryTier] = None,
        mode: Optional[RetrievalMode] = None,
    ) -> list[MemorySearchResult]:
        # Resolve retrieval preset: per-query mode > config mode > defaults
        preset = self.config.get_retrieval_preset()
        if mode is not None:
            preset = dict(RETRIEVAL_MODE_PRESETS[mode])
        effective_top_k = min(top_k or preset["top_k"], 1000)

        embedding = self.embedder.embed(query)

        # Auto-parse temporal hints when enabled and the caller did not pass
        # explicit time_after/time_before. The parsed window is used as a
        # SOFT BOOST in score_and_rank (not a hard filter), so a wrong parse
        # cannot wipe out the candidate pool. Explicit caller-set time_after
        # / time_before still filter, since the caller is asserting intent.
        # See widemem/retrieval/temporal.py for the boost semantics.
        temporal_boost_window: Optional[tuple] = None
        if (
            self.config.parse_temporal_hints
            and time_after is None
            and time_before is None
            and looks_temporal(query)
        ):
            parsed_after, parsed_before = parse_temporal_hints(query)
            if parsed_after is not None or parsed_before is not None:
                temporal_boost_window = (parsed_after, parsed_before)

        filters: Dict[str, Any] = {}
        if user_id:
            filters["user_id"] = user_id
        if agent_id:
            filters["agent_id"] = agent_id
        if tier:
            filters["tier"] = tier.value

        scoring_config, sim_first = self._adapt_scoring(query, self.config.scoring)
        fetch_multiplier = preset["fetch_k_multiplier"] if sim_first else 3
        fetch_k = effective_top_k * fetch_multiplier
        search_results, now = self._collect_search_candidates(
            query=query,
            embedding=embedding,
            fetch_k=fetch_k,
            filters=filters or None,
        )

        ranked = score_and_rank(
            results=search_results,
            config=scoring_config,
            time_after=time_after,
            time_before=time_before,
            topic_weights=self.config.topics.weights or None,
            ymyl_config=self.config.ymyl if self.config.ymyl.enabled else None,
            similarity_first=sim_first,
            similarity_boost=preset.get("similarity_boost", 0.15),
            temporal_boost_window=temporal_boost_window,
        )

        if self.config.enable_entity_index and self.config.entity_boost_weight > 0:
            ranked = apply_entity_boost(
                ranked,
                extract_entities(query),
                weight=self.config.entity_boost_weight,
                attenuation=self.config.entity_boost_attenuation,
            )

        use_hierarchy = preset.get("enable_hierarchy", self.config.enable_hierarchy)
        if use_hierarchy and tier is None:
            preferred = classify_query(query)
            ranked = route_results(ranked, preferred)

        return ranked[:effective_top_k]

    def _collect_search_candidates(
        self,
        query: str,
        embedding: list[float],
        fetch_k: int,
        filters: Optional[Dict[str, Any]] = None,
        stop_event: Optional[asyncio.Event] = None,
    ) -> tuple[list[MemorySearchResult], datetime]:
        raw_results = self.vector_store.search(
            vector=embedding,
            top_k=fetch_k,
            filters=filters,
        )

        now = datetime.now(timezone.utc)
        ttl_cutoff = now - timedelta(days=self.config.ttl_days) if self.config.ttl_days else None

        search_results: list[MemorySearchResult] = []
        for id, score, metadata in raw_results:
            if stop_event is not None and stop_event.is_set():
                break
            created_at = _parse_ts(metadata.get("created_at"), now)
            # YMYL rows are exempt from decay by design, and a TTL cut here
            # would evict them before scoring ever sees them, which is the
            # same outcome decay immunity exists to prevent.
            if ttl_cutoff and created_at < ttl_cutoff and not metadata.get("ymyl_category"):
                continue
            search_results.append(MemorySearchResult(
                memory=Memory(
                    id=id,
                    content=metadata.get("content", ""),
                    user_id=metadata.get("user_id"),
                    agent_id=metadata.get("agent_id"),
                    importance=metadata.get("importance", 5.0),
                    tier=MemoryTier(metadata.get("tier", "fact")),
                    ymyl_category=metadata.get("ymyl_category"),
                    created_at=created_at,
                    updated_at=_parse_ts(metadata.get("updated_at"), now),
                    event_time=_parse_ts_opt(metadata.get("event_time")),
                    entities=metadata.get("entities") or [],
                ),
                similarity_score=score,
                raw_similarity_score=score,
            ))

        # Hybrid retrieval: blend BM25 keyword scores into similarity_score
        # within the candidate pool. Default off; opt-in via
        # MemoryConfig.enable_hybrid_search. The BM25 weight scales by
        # detected query type: disabled for multi-hop queries (where the
        # importance-weighted vector signal already wins), full for
        # factual queries (where keyword matching helps surface specific
        # terms), reduced for temporal and broad queries. See
        # WideMemory._adapt_bm25_weight for the mapping.
        if self.config.enable_hybrid_search and search_results:
            effective_bm25_weight = self._adapt_bm25_weight(
                query, self.config.hybrid_bm25_weight
            )
            if effective_bm25_weight > 0:
                from widemem.retrieval.hybrid import blend_hybrid_scores
                blend_hybrid_scores(
                    search_results,
                    query,
                    bm25_weight=effective_bm25_weight,
                )

        return search_results, now

    def summarize(
        self,
        user_id: Optional[str] = None,
        agent_id: Optional[str] = None,
        force: bool = False,
    ) -> List[Memory]:
        return self._hierarchy.maybe_summarize(
            user_id=user_id,
            agent_id=agent_id,
            force=force,
        )

    def pin(
        self,
        text: str,
        user_id: Optional[str] = None,
        agent_id: Optional[str] = None,
        importance: float = 9.0,
    ) -> AddResult:
        """Store a memory with elevated importance. Use when the user explicitly
        asks to remember something, corrects a forgotten fact, or repeats
        information that should not be forgotten."""
        if not text or not text.strip():
            return AddResult(memories=[])
        if len(text) > self.MAX_TEXT_LENGTH:
            raise ValueError(
                f"Text too long ({len(text)} chars). Maximum is {self.MAX_TEXT_LENGTH}."
            )
        result = self.pipeline.process(text=text, user_id=user_id, agent_id=agent_id)

        for memory in result.memories:
            if memory.importance < importance:
                memory.importance = importance
                embedding = self.embedder.embed(memory.content)
                self.vector_store.update(
                    id=memory.id,
                    vector=embedding,
                    metadata=self.pipeline._memory_to_metadata(memory),
                )
                # The pipeline logged the ADD; raising importance is a second
                # write to the same row. Content is unchanged, so both sides
                # carry it: the entry records that the row was modified, not
                # that the fact changed.
                self._history_store.log(
                    memory.id,
                    MemoryAction.UPDATE,
                    old_content=memory.content,
                    new_content=memory.content,
                )

        return result

    def get(self, memory_id: str) -> Optional[Memory]:
        result = self.vector_store.get(memory_id)
        if result is None:
            return None
        _, metadata = result
        kwargs: Dict[str, Any] = {
            "id": memory_id,
            "content": metadata.get("content", ""),
            "user_id": metadata.get("user_id"),
            "agent_id": metadata.get("agent_id"),
            "run_id": metadata.get("run_id"),
            "tier": MemoryTier(metadata.get("tier", "fact")),
            "importance": metadata.get("importance", 5.0),
            "content_hash": metadata.get("content_hash", ""),
            "ymyl_category": metadata.get("ymyl_category"),
            "entities": metadata.get("entities") or [],
            "metadata": metadata.get("metadata")
            if isinstance(metadata.get("metadata"), dict)
            else {},
        }
        for ts_field in ("created_at", "updated_at", "event_time"):
            ts_str = metadata.get(ts_field)
            if ts_str:
                try:
                    kwargs[ts_field] = as_utc(datetime.fromisoformat(ts_str))
                except (ValueError, TypeError):
                    pass
        return Memory(**kwargs)

    def delete(self, memory_id: str) -> None:
        existing = self.vector_store.get(memory_id)
        if existing is None:
            return
        old_content = existing[1].get("content")
        self.vector_store.delete(memory_id)
        self._history_store.log(memory_id, MemoryAction.DELETE, old_content=old_content)

    def purge_expired(
        self,
        older_than_days: int,
        user_id: Optional[str] = None,
        include_ymyl: bool = False,
        dry_run: bool = False,
    ) -> int:
        """Permanently remove memories created more than `older_than_days` ago.

        `ttl_days` is a search-time filter: it hides old memories from
        `search()` and leaves them on disk, where `get()`, `count()` and
        `export_json()` still return them. This is the deletion counterpart,
        and it is explicit on purpose. A retention policy that runs itself on
        a config value would delete data on upgrade.

        YMYL rows are skipped unless `include_ymyl` is set. Decay immunity
        exists so a medication or allergy does not age out of memory; a
        retention sweep that quietly removed them would defeat it. Passing
        `include_ymyl=True` is the caller stating that legal retention beats
        clinical recall for their deployment.

        Every removal goes through `delete()`, so each one leaves a history
        entry carrying the content it removed. Returns the number of memories
        removed, or with `dry_run` the number that would be.
        """
        if older_than_days < 0:
            raise ValueError("older_than_days must not be negative")

        now = datetime.now(timezone.utc)
        cutoff = now - timedelta(days=older_than_days)
        # `is not None` rather than a truth test: an empty string is a scope
        # the caller supplied, and falling through to "no filter" on it would
        # turn a scoped purge into a whole-store one.
        filters: Dict[str, str] = {} if user_id is None else {"user_id": user_id}
        scope = filters or None
        # Size the request from the store instead of a constant. The old
        # 1,000,000 cap was silently binding: every backend honours
        # `max_results` (FAISS stops appending, qdrant scrolls with it,
        # pgvector adds a LIMIT), so a larger store had its tail examined by
        # nothing while the returned count still read as a completed sweep.
        # Asking for one more than the store reports means our own cap cannot
        # be what truncates the view; a row added between the two calls shows
        # up as an extra rather than as a silent omission.
        #
        # This materialises every in-scope row, which is what the old cap did
        # up to its limit. Bounded-memory paging needs an offset on the store
        # interface, which is a wider change than this fix.
        items = self.vector_store.list_all(
            filters=scope, max_results=self.vector_store.count(filters=scope) + 1
        )

        doomed = []
        for memory_id, metadata in items:
            if metadata.get("ymyl_category") and not include_ymyl:
                continue
            # An unreadable created_at falls back to now, which is never past
            # the cutoff, so a row whose age cannot be established is kept.
            created_at = _parse_ts(metadata.get("created_at"), now)
            if created_at < cutoff:
                doomed.append(memory_id)

        if dry_run:
            return len(doomed)

        # Without this each delete triggers a full index rewrite, which is
        # O(n) per row and quadratic over the sweep: 2,000 rows measured at
        # 11s before batching. History entries still commit one at a time.
        # A purge destroys data, so each removal is durable before the next
        # begins; the index flush is deferred, not the record of it.
        with self.vector_store.batch_writes():
            for memory_id in doomed:
                self.delete(memory_id)
        return len(doomed)

    def get_history(self, memory_id: str) -> List[HistoryEntry]:
        return self._history_store.get_history(memory_id)

    def count(
        self,
        user_id: Optional[str] = None,
        agent_id: Optional[str] = None,
        tier: Optional[MemoryTier] = None,
    ) -> int:
        filters: Dict[str, str] = {}
        if user_id:
            filters["user_id"] = user_id
        if agent_id:
            filters["agent_id"] = agent_id
        if tier:
            filters["tier"] = tier.value
        return self.vector_store.count(filters=filters or None)

    def export_json(
        self,
        user_id: Optional[str] = None,
        agent_id: Optional[str] = None,
    ) -> str:
        filters: Dict[str, str] = {}
        if user_id:
            filters["user_id"] = user_id
        if agent_id:
            filters["agent_id"] = agent_id
        items = self.vector_store.list_all(filters=filters or None, max_results=100000)
        memories = []
        for id, metadata in items:
            memories.append({"id": id, **metadata})
        return json.dumps({"memories": memories, "count": len(memories)}, indent=2, default=str)

    def import_json(self, data: str) -> int:
        parsed = json.loads(data)
        imported = 0
        # First pass: validate and build every (id, metadata, content) record.
        # Second pass: embed all contents in a single batched call instead of
        # one embedder round-trip per memory. Insertion order is preserved.
        pending: List[Tuple[str, Dict[str, Any]]] = []
        contents: List[str] = []
        seen_ids: set[str] = set()
        for item in parsed.get("memories", []):
            memory_id = item.get("id")
            content = item.get("content", "")
            if not content or len(content) > 50000:
                continue
            if memory_id:
                if memory_id in seen_ids:
                    continue
                if self.vector_store.get(memory_id):
                    continue
            raw_importance = item.get("importance", 5.0)
            try:
                importance = max(0.0, min(10.0, float(raw_importance)))
            except (TypeError, ValueError):
                importance = 5.0
            raw_tier = item.get("tier", "fact")
            try:
                tier = MemoryTier(raw_tier)
            except ValueError:
                tier = MemoryTier.FACT
            memory = Memory(
                id=memory_id or str(uuid.uuid4()),
                content=content,
                user_id=item.get("user_id"),
                agent_id=item.get("agent_id"),
                run_id=item.get("run_id"),
                importance=importance,
                tier=tier,
                content_hash=item.get("content_hash", ""),
                ymyl_category=item.get("ymyl_category"),
            )
            metadata = {
                "content": memory.content,
                "user_id": memory.user_id,
                "agent_id": memory.agent_id,
                "run_id": memory.run_id,
                "tier": memory.tier.value,
                "importance": memory.importance,
                "content_hash": memory.content_hash,
                "created_at": item.get("created_at", memory.created_at.isoformat()),
                "updated_at": item.get("updated_at", memory.updated_at.isoformat()),
            }
            # Written conditionally: an unconditional None here would stamp a
            # null category onto rows the store has no category for, and the
            # YMYL checks downstream read this key's presence.
            if memory.ymyl_category:
                metadata["ymyl_category"] = memory.ymyl_category
            if item.get("event_time"):
                metadata["event_time"] = item["event_time"]
            if item.get("entities"):
                metadata["entities"] = item["entities"]
            # Caller metadata round-trips through export/import. Written
            # conditionally, like ymyl_category above, so rows without any
            # keep their existing shape.
            if isinstance(item.get("metadata"), dict) and item["metadata"]:
                metadata["metadata"] = item["metadata"]
            seen_ids.add(memory.id)
            pending.append((memory.id, metadata))
            contents.append(content)

        if not pending:
            return 0

        embeddings = self.embedder.embed_batch(contents)
        # Logged before the inserts, in one transaction. `pending` is already
        # validated and every row in it is inserted, so the entries are
        # accurate. Writing them first means a crash mid-import leaves audit
        # rows for memories that did not land, which is the recoverable
        # direction; the reverse leaves stored memories no entry accounts for.
        self._history_store.log_many(
            [(mem_id, MemoryAction.ADD, None, metadata["content"]) for mem_id, metadata in pending]
        )
        with self.vector_store.batch_writes():
            for (mem_id, metadata), embedding in zip(pending, embeddings):
                self.vector_store.insert(id=mem_id, vector=embedding, metadata=metadata)
                imported += 1
        return imported

    def backfill_entities(self, max_memories: int = 1_000_000) -> int:
        """Populate `entities` on existing stored memories without
        re-ingestion and without any LLM or embedding call. The stored
        vector is reused as-is. Deterministic and idempotent: memories
        that already carry entities are skipped. Returns the count
        updated."""
        items = self.vector_store.list_all(max_results=max_memories)
        updated = 0
        logged: List[Tuple[str, MemoryAction, str, str]] = []
        for mem_id, metadata in items:
            if metadata.get("entities"):
                continue
            ents = extract_entities(metadata.get("content", ""))
            if not ents:
                continue
            got = self.vector_store.get(mem_id)
            if got is None:
                continue
            vector, meta = got
            meta = dict(meta)
            meta["entities"] = ents
            self.vector_store.update(id=mem_id, vector=vector, metadata=meta)
            # Metadata-only edit: content is identical on both sides, so the
            # entry marks that the row was rewritten without implying the
            # stored fact changed. Collected rather than logged per row, so a
            # million-row backfill does not pay a million fsyncs.
            content = meta.get("content", "")
            logged.append((mem_id, MemoryAction.UPDATE, content, content))
            updated += 1
        self._history_store.log_many(logged)
        return updated

    @staticmethod
    def _adapt_scoring(query: str, default: ScoringConfig) -> tuple:
        """Adapt scoring weights based on query type. Returns (ScoringConfig, similarity_first)."""
        q = query.lower().strip()

        # Temporal queries — boost recency, reduce importance
        temporal_signals = ("when ", "what time", "what date", "how long ago",
                           "last time", "recently", "before the", "after the",
                           "how recent", "what year", "what month")
        if any(q.startswith(s) or s in q for s in temporal_signals):
            return ScoringConfig(
                decay_function=default.decay_function,
                decay_rate=default.decay_rate,
                similarity_weight=0.40,
                importance_weight=0.10,
                recency_weight=0.50,
            ), False

        # Simple factual queries — boost similarity, reduce importance, enable similarity_first
        factual_starts = ("where ", "who ", "what is ", "what was ", "what does ",
                         "what did ", "what are ", "what were ", "what do ",
                         "how old ", "how much ", "how many ",
                         "which ", "name ", "is ", "was ",
                         "does ", "did ", "has ", "have ")
        is_short_what = q.startswith("what ") and len(q.split()) <= 10
        multi_hop_signals = ("relationship between", "how does", "compare", "contrast",
                            "connection between", "relate to", "in common")
        is_multi_hop = any(s in q for s in multi_hop_signals)
        if (any(q.startswith(s) for s in factual_starts) or is_short_what) and not is_multi_hop:
            return ScoringConfig(
                decay_function=default.decay_function,
                decay_rate=default.decay_rate,
                similarity_weight=0.75,
                importance_weight=0.10,
                recency_weight=0.15,
            ), True  # similarity_first for factual queries

        # Multi-hop / broad / default — keep configured weights, no similarity_first
        return default, False

    @staticmethod
    def _adapt_bm25_weight(query: str, configured_weight: float) -> float:
        """Scale hybrid BM25 weight by detected query type.

        Multi-hop queries need importance-weighted retrieval to surface
        the right connecting facts; BM25's keyword matching dilutes that
        signal (the v1.5 regression had 41 multi-hop failures where the
        BM25 blend pulled keyword-matching but topically-wrong memories
        to the top of the pool). For multi-hop we disable BM25 entirely.

        Factual queries benefit from keyword matching for specific terms
        (names, dates, numbers). We pass the configured weight through
        unchanged.

        Temporal and broad queries get reduced weight to keep BM25 from
        dominating signals that matter more for those question shapes
        (recency for temporal, importance for broad).

        Classification follows the same signal lists as _adapt_scoring
        to keep query-type behavior consistent across the scoring and
        the hybrid paths.
        """
        q = query.lower().strip()

        multi_hop_signals = ("relationship between", "how does", "compare", "contrast",
                            "connection between", "relate to", "in common")
        if any(s in q for s in multi_hop_signals):
            return 0.0

        # Aggregation queries count or enumerate occurrences across many
        # memories ("how many times...", "what kinds of...", "which deals
        # has..."). Their answers are hypersensitive to the retrieved set,
        # and BM25 keyword churn swaps set members (9 val-run J=1 -> J=0
        # flips, all What/Which/How-many aggregation shapes). Disable BM25;
        # "how many X does she have" stays factual because it asks for one
        # present-state fact, not a count of past occurrences.
        aggregation_signals = ("how many times", "what kinds of", "what kind of",
                              "what things", "what activities", "which activities",
                              " events")
        if any(s in q for s in aggregation_signals):
            return 0.0
        if "how many" in q and " does " not in q and any(
                a in q for a in (" did ", " has ", " have ")):
            return 0.0
        if q.startswith("which ") and (" has " in q or " have " in q):
            return 0.0

        temporal_signals = ("when ", "what time", "what date", "how long ago",
                           "last time", "recently", "before the", "after the",
                           "how recent", "what year", "what month")
        if any(q.startswith(s) or s in q for s in temporal_signals):
            return configured_weight * 0.4

        factual_starts = ("where ", "who ", "what is ", "what was ", "what does ",
                         "what did ", "what are ", "what were ", "what do ",
                         "how old ", "how much ", "how many ",
                         "which ", "name ")
        is_short_what = q.startswith("what ") and len(q.split()) <= 10
        if any(q.startswith(s) for s in factual_starts) or is_short_what:
            return configured_weight

        # Broad / unknown
        return configured_weight * 0.6

    _LLM_DEFAULT_MODELS = {
        "ollama": "llama3.1:8b",
        "openai": "gpt-4o-mini",
        "anthropic": "claude-haiku-4-5-20251001",
    }
    _EMBEDDING_DEFAULT_MODELS = {
        "sentence-transformers": "all-MiniLM-L6-v2",
        "ollama": "nomic-embed-text",
        "openai": "text-embedding-3-small",
    }
    _EMBEDDING_DIMENSIONS = {
        "all-MiniLM-L6-v2": 384,
        "nomic-embed-text": 768,
        "text-embedding-3-small": 1536,
        "text-embedding-3-large": 3072,
        "text-embedding-ada-002": 1536,
    }

    @classmethod
    def _llm_config(cls, config: LLMConfig) -> LLMConfig:
        if "model" in config.model_fields_set or config.provider not in cls._LLM_DEFAULT_MODELS:
            return config
        return config.model_copy(update={"model": cls._LLM_DEFAULT_MODELS[config.provider]})

    @classmethod
    def _embedding_config(cls, config: EmbeddingConfig) -> EmbeddingConfig:
        update: dict[str, Any] = {}
        model = config.model
        if "model" not in config.model_fields_set and config.provider in cls._EMBEDDING_DEFAULT_MODELS:
            model = cls._EMBEDDING_DEFAULT_MODELS[config.provider]
            update["model"] = model
        if "dimensions" not in config.model_fields_set and model in cls._EMBEDDING_DIMENSIONS:
            update["dimensions"] = cls._EMBEDDING_DIMENSIONS[model]
        return config.model_copy(update=update) if update else config

    def _create_llm(self) -> BaseLLM:
        config = self._llm_config(self.config.llm)
        if config.provider == "openai":
            from widemem.providers.llm.openai import OpenAILLM
            return OpenAILLM(config)
        if config.provider == "anthropic":
            from widemem.providers.llm.anthropic import AnthropicLLM
            return AnthropicLLM(config)
        if config.provider == "ollama":
            from widemem.providers.llm.ollama import OllamaLLM
            return OllamaLLM(config)
        raise ValueError(
            f"Unknown LLM provider: {config.provider}. Supported: openai, anthropic, ollama"
        )

    def _create_embedder(self) -> BaseEmbedder:
        config = self._embedding_config(self.config.embedding)
        if config.provider == "openai":
            from widemem.providers.embeddings.openai import OpenAIEmbedder
            return OpenAIEmbedder(config)
        if config.provider == "sentence-transformers":
            from widemem.providers.embeddings.sentence_transformers import (
                SentenceTransformerEmbedder,
            )
            return SentenceTransformerEmbedder(config)
        if config.provider == "ollama":
            from widemem.providers.embeddings.ollama import OllamaEmbedder
            return OllamaEmbedder(config)
        raise ValueError(
            f"Unknown embedding provider: {config.provider}. Supported: openai, sentence-transformers, ollama"
        )

    def _create_vector_store(self) -> BaseVectorStore:
        provider = self.config.vector_store.provider
        if provider == "faiss":
            from widemem.storage.vector.faiss_store import FAISSVectorStore
            return FAISSVectorStore(
                self.config.vector_store,
                dimensions=self.embedder.dimensions,
            )
        if provider == "qdrant":
            from widemem.storage.vector.qdrant_store import QdrantVectorStore
            return QdrantVectorStore(
                self.config.vector_store,
                dimensions=self.embedder.dimensions,
            )
        if provider == "pgvector":
            from widemem.storage.vector.pgvector_store import PgVectorStore
            return PgVectorStore(
                self.config.vector_store,
                dimensions=self.embedder.dimensions,
            )
        raise ValueError(
            f"Unknown vector store provider: {provider}. "
            "Supported: faiss, qdrant, pgvector"
        )
