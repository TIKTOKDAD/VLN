import asyncio
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

from .inference_engine import InferenceInput, JanusVLNInferenceEngine


@dataclass
class _QueueItem:
    req: InferenceInput
    future: asyncio.Future


class DynamicBatcher:
    def __init__(
        self,
        engine: JanusVLNInferenceEngine,
        max_batch_size: int = 8,
        batch_wait_ms: int = 8,
        max_queue_size: int = 2048,
        request_timeout_s: float = 600.0,
        on_event: Optional[Callable[[str, str, Dict[str, Any]], None]] = None,
    ) -> None:
        self.engine = engine
        self.max_batch_size = max_batch_size
        self.batch_wait_ms = batch_wait_ms
        self.max_queue_size = max_queue_size
        self.request_timeout_s = request_timeout_s
        self.on_event = on_event
        # Queue must be created on the active running loop.
        self.queue: Optional[asyncio.Queue[_QueueItem]] = None
        self._worker_task: Optional[asyncio.Task] = None
        self._stopped = False
        self._last_worker_error: str = ""
        self._loop: Optional[asyncio.AbstractEventLoop] = None

    def _emit(self, request_id: str, stage: str, **extra: Any) -> None:
        if not self.on_event:
            return
        if not request_id:
            return
        self.on_event(request_id, stage, extra)

    async def start(self) -> None:
        current_loop = asyncio.get_running_loop()

        # If batcher is reused on a different event loop, recreate queue/worker on this loop.
        if self._loop is not None and self._loop is not current_loop:
            self._stopped = True
            if self._worker_task is not None and not self._worker_task.done():
                self._worker_task.cancel()
                try:
                    await self._worker_task
                except asyncio.CancelledError:
                    pass
                except RuntimeError:
                    # Task belongs to a different loop and cannot be awaited from here.
                    pass
            self._worker_task = None
            self.queue = None

        self._loop = current_loop
        self._stopped = False
        if self.queue is None:
            self.queue = asyncio.Queue(maxsize=self.max_queue_size)
        if self._worker_task is None or self._worker_task.done():
            self._last_worker_error = ""
            self._worker_task = asyncio.create_task(self._worker(), name="janusvln-batcher")
            self._worker_task.add_done_callback(self._on_worker_done)

    def _on_worker_done(self, task: asyncio.Task) -> None:
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None:
            self._last_worker_error = str(exc)

    async def stop(self) -> None:
        self._stopped = True
        if self._worker_task is not None:
            self._worker_task.cancel()
            try:
                await self._worker_task
            except asyncio.CancelledError:
                pass
            except RuntimeError:
                pass
            self._worker_task = None
        self._loop = None
        self.queue = None

    async def generate(self, req: InferenceInput, timeout_s: Optional[float] = None) -> str:
        await self.start()
        if self._worker_task is None or self._worker_task.done():
            detail = self._last_worker_error or "unknown"
            raise RuntimeError(f"Batch worker is not running: {detail}")
        if self.queue is None:
            raise RuntimeError("Batch queue is not initialized")

        loop = asyncio.get_running_loop()
        future = loop.create_future()
        item = _QueueItem(req=req, future=future)

        try:
            self.queue.put_nowait(item)
        except asyncio.QueueFull as exc:
            raise RuntimeError("Request queue is full") from exc
        self._emit(
            req.request_id,
            "inference_enqueued",
            queue_size_after=self.queue.qsize(),
        )
        if timeout_s is None:
            timeout_s = self.request_timeout_s
        return await asyncio.wait_for(future, timeout=timeout_s)

    def status_snapshot(self) -> Dict[str, Any]:
        queue_size = self.queue.qsize() if self.queue is not None else 0
        return {
            "worker_alive": bool(self._worker_task is not None and not self._worker_task.done()),
            "queue_size": queue_size,
            "last_worker_error": self._last_worker_error,
            "loop_id": id(self._loop) if self._loop is not None else None,
            "request_timeout_s": self.request_timeout_s,
            "max_batch_size": self.max_batch_size,
            "batch_wait_ms": self.batch_wait_ms,
        }

    async def _worker(self) -> None:
        if self.queue is None:
            raise RuntimeError("Batch queue is not initialized")
        queue = self.queue

        while not self._stopped:
            first = await queue.get()
            items = [first]
            deadline = asyncio.get_running_loop().time() + (self.batch_wait_ms / 1000.0)

            while len(items) < self.max_batch_size:
                remain = deadline - asyncio.get_running_loop().time()
                if remain <= 0:
                    break
                try:
                    nxt = await asyncio.wait_for(queue.get(), timeout=remain)
                    items.append(nxt)
                except asyncio.TimeoutError:
                    break

            reqs: List[InferenceInput] = [x.req for x in items]
            for req in reqs:
                self._emit(
                    req.request_id,
                    "inference_dequeued",
                    batch_size=len(reqs),
                    queue_size_now=queue.qsize(),
                )

            t_generate_start = asyncio.get_running_loop().time()
            for req in reqs:
                self._emit(req.request_id, "inference_generate_start", batch_size=len(reqs))
            try:
                first_kwargs = reqs[0].gen_kwargs
                same_gen_kwargs = all(r.gen_kwargs == first_kwargs for r in reqs)
                if same_gen_kwargs:
                    results = await asyncio.to_thread(self.engine.infer_batch, reqs)
                else:
                    # Keep outputs deterministic per request when mixed sampling settings are queued together.
                    results = []
                    for req in reqs:
                        one = await asyncio.to_thread(self.engine.infer, req)
                        results.append(one)
            except Exception as exc:
                elapsed_ms = (asyncio.get_running_loop().time() - t_generate_start) * 1000.0
                for req in reqs:
                    self._emit(
                        req.request_id,
                        "inference_generate_error",
                        elapsed_ms=round(elapsed_ms, 3),
                        error=str(exc),
                    )
                for x in items:
                    if not x.future.done():
                        x.future.set_exception(exc)
                continue

            elapsed_ms = (asyncio.get_running_loop().time() - t_generate_start) * 1000.0
            for req in reqs:
                self._emit(
                    req.request_id,
                    "inference_generate_done",
                    elapsed_ms=round(elapsed_ms, 3),
                    batch_size=len(reqs),
                )

            for x, result in zip(items, results):
                if not x.future.done():
                    x.future.set_result(result)
