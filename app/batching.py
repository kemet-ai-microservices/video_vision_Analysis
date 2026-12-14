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
    ) -> None:
        if max_batch_size < 1:
            raise ValueError("max_batch_size must be >= 1")
        self.name = name
        self.process_batch = process_batch
        self.max_batch_size = max_batch_size
        self.max_wait = max(0.0, max_wait_ms) / 1000.0
        self.max_queue = max_queue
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
                results = [exc] * len(batch)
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
