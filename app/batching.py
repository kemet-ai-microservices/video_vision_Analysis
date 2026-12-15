"""Dynamic micro-batching for single-GPU HuggingFace models (no vLLM).

Concurrent requests are queued; one background worker drains the queue into
batches of up to ``max_batch_size`` items (waiting at most ``max_wait_ms`` for
a batch to fill) and runs them through ``process_batch`` in a worker thread.
While the GPU is busy, new requests pile up and form the next batch, so
throughput scales with load without running several model copies.
"""

from __future__ import annotations

import asyncio
import os
import time
from dataclasses import dataclass, field
import gc
import traceback
from typing import Any, Callable, Generic, Sequence, TypeVar

from loguru import logger

T = TypeVar("T")
R = TypeVar("R")


class QueueFullError(RuntimeError):
    """Raised when the pending-request queue is at capacity."""


@dataclass
class _Pending(Generic[T]):
    item: T
    future: asyncio.Future
    enqueued_at: float = field(default_factory=time.perf_counter)


class MicroBatcher(Generic[T, R]):
    def __init__(
        self,
        name: str,
        process_batch: Callable[[list[T]], Sequence[R | BaseException]],
        max_batch_size: int,
        max_wait_ms: float,
        max_queue: int,
        on_idle: Callable[[], None] | None = None,
    ) -> None:
        if max_batch_size < 1:
            raise ValueError("max_batch_size must be >= 1")
        self.name = name
        self.process_batch = process_batch
        self.max_batch_size = max_batch_size
        self.max_wait = max(0.0, max_wait_ms) / 1000.0
        self.max_queue = max_queue
        # Called (in a worker thread) after a batch when nothing else is
        # queued: lets the service give per-request memory back while the
        # model itself stays loaded.
        self.on_idle = on_idle
        self._queue: asyncio.Queue[_Pending[T]] | None = None
        self._worker: asyncio.Task | None = None
        self.in_flight = 0

    @property
    def queued(self) -> int:
        return self._queue.qsize() if self._queue is not None else 0

    def start(self) -> None:
        self._queue = asyncio.Queue(maxsize=self.max_queue)
        self._worker = asyncio.create_task(self._run(), name=f"{self.name}-batcher")

    async def stop(self) -> None:
        if self._worker is not None:
            self._worker.cancel()
            try:
                await self._worker
            except asyncio.CancelledError:
                pass
        if self._queue is not None:
            while not self._queue.empty():
                pending = self._queue.get_nowait()
                if not pending.future.done():
                    pending.future.set_exception(RuntimeError("Service shutting down"))

    async def submit(self, item: T) -> R:
        if self._queue is None:
            raise RuntimeError(f"{self.name} batcher is not running")
        future = asyncio.get_running_loop().create_future()
        try:
            self._queue.put_nowait(_Pending(item, future))
        except asyncio.QueueFull as exc:
            raise QueueFullError(
                f"{self.name} queue is full ({self.max_queue} pending requests)"
            ) from exc
        return await future

    async def submit_many(self, items: Sequence[T]) -> list[R]:
        """Queue several items at once (all or none) and wait for all results.

        Each item is batched on its own, so items of one request can share a
        batch with items of other requests. If the queue cannot hold all of
        them, nothing is queued and ``QueueFullError`` is raised.
        """
        if self._queue is None:
            raise RuntimeError(f"{self.name} batcher is not running")
        if self.max_queue > 0 and self._queue.qsize() + len(items) > self.max_queue:
            raise QueueFullError(
                f"{self.name} queue is full ({self.queued}/{self.max_queue} pending items)"
            )
        loop = asyncio.get_running_loop()
        futures = [loop.create_future() for _ in items]
        for item, future in zip(items, futures):
            self._queue.put_nowait(_Pending(item, future))
        try:
            return list(await asyncio.gather(*futures))
        except BaseException:
            # client gone or one item failed: let the worker skip the rest
            for future in futures:
                future.cancel()
            raise

    async def _collect(self) -> list[_Pending[T]]:
        assert self._queue is not None
        batch = [await self._queue.get()]
        deadline = time.perf_counter() + self.max_wait
        while len(batch) < self.max_batch_size:
            # Grab whatever is already waiting without delay.
            try:
                batch.append(self._queue.get_nowait())
                continue
            except asyncio.QueueEmpty:
                pass
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                break
            try:
                batch.append(await asyncio.wait_for(self._queue.get(), remaining))
            except asyncio.TimeoutError:
                break
        # Drop requests whose clients already went away.
        return [pending for pending in batch if not pending.future.done()]

    async def _run(self) -> None:
        while True:
            batch = await self._collect()
            if not batch:
                continue
            self.in_flight = len(batch)
            started = time.perf_counter()
            try:
                results = await asyncio.to_thread(
                    self.process_batch, [pending.item for pending in batch]
                )
                if len(results) != len(batch):
                    raise RuntimeError(
                        f"{self.name}: got {len(results)} results for {len(batch)} items"
                    )
            except Exception as exc:  # whole-batch failure
                logger.exception("{} batch of {} failed", self.name, len(batch))
                results = [release_exception(exc)] * len(batch)
            finally:
                self.in_flight = 0

            elapsed = time.perf_counter() - started
            oldest_wait = started - min(pending.enqueued_at for pending in batch)
            logger.info(
                "{} batch size={} compute={:.2f}s max_queue_wait={:.2f}s queued={}",
                self.name, len(batch), elapsed, oldest_wait, self.queued,
            )
            for pending, result in zip(batch, results):
                if pending.future.done():
                    continue
                if isinstance(result, BaseException):
                    pending.future.set_exception(result)
                else:
                    pending.future.set_result(result)

            # Drop this batch's inputs/results now instead of keeping them
            # alive until the next request arrives (can be GBs of frames).
            del batch, results
            pending = result = None  # noqa: F841

            if self.on_idle is not None and self.queued == 0:
                try:
                    await asyncio.to_thread(self.on_idle)
                except Exception:  # noqa: BLE001 - never kill the worker
                    logger.exception("{} on_idle cleanup failed", self.name)

    def stats(self) -> dict[str, Any]:
        return {
            "max_batch_size": self.max_batch_size,
            "max_wait_ms": round(self.max_wait * 1000, 1),
            "max_queue": self.max_queue,
            "queued": self.queued,
            "in_flight": self.in_flight,
        }


def env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    return int(value) if value not in (None, "") else default


def env_float(name: str, default: float) -> float:
    value = os.environ.get(name)
    return float(value) if value not in (None, "") else default


def release_exception(exc: BaseException) -> BaseException:
    """Drop the frames a traceback keeps alive (they can hold GPU tensors).

    The message is kept; only the local variables of the failed call go.
    """
    if exc.__traceback__ is not None:
        traceback.clear_frames(exc.__traceback__)
    return exc


def release_torch_memory() -> None:
    """Free per-request memory: collect reference cycles, then hand cached
    CUDA blocks no tensor uses back to the driver. Loaded weights are live
    tensors, so they are never touched."""
    gc.collect()
    import torch

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
