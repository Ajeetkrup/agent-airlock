"""Isolated bulkhead pools and backpressure queues initialized strictly inside lifespan."""

from __future__ import annotations

import asyncio
import multiprocessing
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from typing import Any, TypeVar

T = TypeVar("T")


class PdfPoolUnavailableError(RuntimeError):
    """Raised when the isolated PDF worker process crashes and must be recycled."""


class BulkheadRuntime:
    """Manages isolated execution bulkheads for LLM, PDF, CPU, and Replay workloads.

    Must ONLY be instantiated inside FastAPI lifespan (never at module import time)
    so ``spawn`` child processes do not recursively create pools.
    """

    def __init__(
        self,
        *,
        interactive_llm_concurrency: int = 8,
        replay_llm_concurrency: int = 2,
        pdf_admission_concurrency: int = 2,
        pdf_timeout_seconds: float = 15.0,
        pdf_max_workers: int = 1,
        pdf_max_tasks_per_child: int = 25,
        cpu_max_workers: int = 2,
        replay_queue_maxsize: int = 200,
    ) -> None:
        self.interactive_llm_sem = asyncio.Semaphore(interactive_llm_concurrency)
        self.replay_llm_sem = asyncio.Semaphore(replay_llm_concurrency)
        self.pdf_admission_sem = asyncio.Semaphore(pdf_admission_concurrency)
        self.pdf_timeout_seconds = pdf_timeout_seconds
        self._pdf_max_workers = pdf_max_workers
        self._pdf_max_tasks_per_child = pdf_max_tasks_per_child
        self._mp_context = multiprocessing.get_context("spawn")
        self._pdf_pool_lock = asyncio.Lock()
        self._pdf_exec_lock = asyncio.Lock()
        self._pdf_pool: ProcessPoolExecutor = self._create_pdf_pool()
        self._cpu_pool: ThreadPoolExecutor = ThreadPoolExecutor(
            max_workers=cpu_max_workers,
            thread_name_prefix="airlock-cpu",
        )
        self.replay_queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(
            maxsize=replay_queue_maxsize
        )
        self.dropped_replay_count: int = 0
        self._closed: bool = False

    def _create_pdf_pool(self) -> ProcessPoolExecutor:
        return ProcessPoolExecutor(
            max_workers=self._pdf_max_workers,
            max_tasks_per_child=self._pdf_max_tasks_per_child,
            mp_context=self._mp_context,
        )

    @property
    def pdf_process_pool(self) -> ProcessPoolExecutor:
        return self._pdf_pool

    @property
    def cpu_thread_pool(self) -> ThreadPoolExecutor:
        return self._cpu_pool

    @property
    def is_ready(self) -> bool:
        return not self._closed and self._pdf_pool is not None and self._cpu_pool is not None

    async def run_in_pdf_pool(
        self,
        fn: Callable[..., T],
        *args: Any,
        timeout: float | None = None,
    ) -> T:
        """Execute a pure leaf PDF worker function inside the isolated spawn process pool.

        Enforces a single total deadline across semaphore admission and worker execution,
        and kills/recycles the worker pool on either ``TimeoutError`` or ``BrokenProcessPool``.
        """
        if self._closed:
            raise PdfPoolUnavailableError("BulkheadRuntime has been shut down")

        effective_timeout = self.pdf_timeout_seconds if timeout is None else timeout
        deadline = time.monotonic() + max(0.0, effective_timeout)

        await asyncio.wait_for(
            self.pdf_admission_sem.acquire(),
            timeout=max(0.0, deadline - time.monotonic()),
        )
        try:
            lock_remaining = deadline - time.monotonic()
            if lock_remaining <= 0:
                raise TimeoutError("PDF processing deadline exceeded while waiting for admission")

            await asyncio.wait_for(self._pdf_exec_lock.acquire(), timeout=lock_remaining)
            try:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(
                        "PDF processing deadline exceeded while waiting for worker pool"
                    )

                pool = self._pdf_pool
                loop = asyncio.get_running_loop()
                try:
                    return await asyncio.wait_for(
                        loop.run_in_executor(pool, fn, *args),
                        timeout=remaining,
                    )
                except TimeoutError:
                    await self._recycle_pdf_pool(pool, kill_workers=True)
                    raise
                except BrokenProcessPool as exc:
                    await self._recycle_pdf_pool(pool, kill_workers=True)
                    raise PdfPoolUnavailableError(
                        "PDF worker process terminated unexpectedly; pool recycled"
                    ) from exc
            finally:
                self._pdf_exec_lock.release()
        finally:
            self.pdf_admission_sem.release()

    @staticmethod
    def _terminate_pool_workers(pool: ProcessPoolExecutor) -> None:
        processes = getattr(pool, "_processes", None) or {}
        worker_list = list(processes.values())
        for proc in worker_list:
            try:
                if proc.is_alive():
                    proc.kill()
            except Exception:
                pass
        for proc in worker_list:
            try:
                proc.join(timeout=1.0)
            except Exception:
                pass

    async def _recycle_pdf_pool(
        self,
        broken_pool: ProcessPoolExecutor,
        *,
        kill_workers: bool = True,
    ) -> None:
        async with self._pdf_pool_lock:
            if self._pdf_pool is not broken_pool or self._closed:
                return
            if kill_workers:
                self._terminate_pool_workers(broken_pool)
            try:
                broken_pool.shutdown(wait=False, cancel_futures=True)
            except Exception:
                pass
            self._pdf_pool = self._create_pdf_pool()

    async def run_in_cpu_pool(self, fn: Callable[..., T], *args: Any) -> T:
        """Execute CPU-bound work (ONNX NER, regex masking, DuckDB) in the bounded thread pool."""
        if self._closed:
            raise RuntimeError("BulkheadRuntime has been shut down")
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._cpu_pool, fn, *args)

    def enqueue_replay_nowait(self, item: dict[str, Any]) -> bool:
        """Non-blocking replay enqueue; drops on backpressure and increments dropped_replay_count."""
        try:
            self.replay_queue.put_nowait(item)
            return True
        except asyncio.QueueFull:
            self.dropped_replay_count += 1
            return False

    async def shutdown(self) -> None:
        """Tear down both pools cleanly during FastAPI lifespan shutdown."""
        if self._closed:
            return
        self._closed = True
        async with self._pdf_pool_lock:
            try:
                self._pdf_pool.shutdown(wait=False, cancel_futures=True)
            except Exception:
                pass
        try:
            self._cpu_pool.shutdown(wait=False, cancel_futures=True)
        except Exception:
            pass
