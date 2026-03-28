import asyncio
import base64
import hashlib
import itertools
import json
import time
import uuid
from collections import OrderedDict
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from PIL import Image

from .batcher import DynamicBatcher
from .inference_engine import InferenceInput, JanusVLNInferenceEngine


_LIVE_LOGS: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
_LIVE_LOGS_LIMIT = 200


class ChatCompletionRequest(BaseModel):
    model: str
    messages: List[Dict[str, Any]]
    temperature: Optional[float] = 0.0
    top_p: Optional[float] = None
    max_tokens: Optional[int] = 24
    n: int = 1
    stream: bool = False
    strict_single_turn: bool = True
    debug_timing: bool = False
    client_request_id: Optional[str] = None


class ModelCard(BaseModel):
    id: str
    object: str = "model"
    created: int = Field(default_factory=lambda: int(time.time()))
    owned_by: str = "janusvln"


def _new_log_bucket() -> Dict[str, Any]:
    return {
        "events": [],
        "done": False,
        "error": None,
        "created": time.time(),
        "updated": time.time(),
    }


def _touch_live_log_capacity() -> None:
    while len(_LIVE_LOGS) > _LIVE_LOGS_LIMIT:
        _LIVE_LOGS.popitem(last=False)


def _append_live_log(request_id: str, stage: str, message: str, **extra: Any) -> None:
    bucket = _LIVE_LOGS.get(request_id)
    if bucket is None:
        bucket = _new_log_bucket()
        _LIVE_LOGS[request_id] = bucket
    event = {
        "ts": time.time(),
        "stage": stage,
        "message": message,
    }
    if extra:
        event["extra"] = extra
    bucket["events"].append(event)
    bucket["updated"] = time.time()
    _LIVE_LOGS.move_to_end(request_id)
    _touch_live_log_capacity()


def _finish_live_log(request_id: str, error: Optional[str] = None) -> None:
    bucket = _LIVE_LOGS.get(request_id)
    if bucket is None:
        bucket = _new_log_bucket()
        _LIVE_LOGS[request_id] = bucket
    bucket["done"] = True
    bucket["error"] = error
    bucket["updated"] = time.time()
    _LIVE_LOGS.move_to_end(request_id)
    _touch_live_log_capacity()


def _decode_data_url(url: str) -> bytes:
    if "base64," not in url:
        raise ValueError("Unsupported data URL")
    _, b64 = url.split("base64,", 1)
    return base64.b64decode(b64)


async def _load_image_from_url(url: str) -> Image.Image:
    if url.startswith("data:image"):
        data = _decode_data_url(url)
    elif url.startswith("http://") or url.startswith("https://"):
        async with httpx.AsyncClient(timeout=20.0, follow_redirects=True) as client:
            resp = await client.get(url)
            resp.raise_for_status()
            data = resp.content
    else:
        raise ValueError("Only data URL and http(s) image URL are supported")

    image = Image.open(BytesIO(data)).convert("RGB")
    return image


def _extract_texts_and_images_from_content(content: Any) -> Tuple[List[str], List[str]]:
    texts: List[str] = []
    image_urls: List[str] = []

    if isinstance(content, str):
        if content.strip():
            texts.append(content.strip())
        return texts, image_urls

    if not isinstance(content, list):
        return texts, image_urls

    for item in content:
        item_type = item.get("type")
        if item_type in ("text", "input_text"):
            text_value = item.get("text") or item.get("input_text")
            if text_value and str(text_value).strip():
                texts.append(str(text_value).strip())
        elif item_type in ("image_url", "input_image"):
            image_field = item.get("image_url") or item.get("input_image")
            if isinstance(image_field, str):
                image_url = image_field
            elif isinstance(image_field, dict):
                image_url = image_field.get("url")
            else:
                image_url = None
            if image_url:
                image_urls.append(image_url)

    return texts, image_urls


def _iter_target_messages(messages: List[Dict[str, Any]], strict_single_turn: bool) -> List[Dict[str, Any]]:
    if strict_single_turn:
        for msg in reversed(messages):
            if msg.get("role") == "user":
                return [msg]
        return []
    return [msg for msg in messages if msg.get("role") == "user"]


async def _extract_task_and_images(
    messages: List[Dict[str, Any]],
    strict_single_turn: bool,
) -> Tuple[str, List[Image.Image]]:
    texts: List[str] = []
    images: List[Image.Image] = []

    for msg in _iter_target_messages(messages, strict_single_turn=strict_single_turn):
        cur_texts, cur_image_urls = _extract_texts_and_images_from_content(msg.get("content"))
        texts.extend(cur_texts)
        for image_url in cur_image_urls:
            images.append(await _load_image_from_url(image_url))

    task = "\n".join(texts).strip()
    return task, images


def _build_input_fingerprint(
    model: str,
    strict_single_turn: bool,
    task: str,
    images: List[Image.Image],
    temperature: Optional[float],
    top_p: Optional[float],
    max_tokens: Optional[int],
) -> str:
    hasher = hashlib.sha256()
    payload = {
        "model": model,
        "strict_single_turn": strict_single_turn,
        "task": task,
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
        "image_meta": [
            {"size": list(img.size), "mode": img.mode} for img in images
        ],
    }
    hasher.update(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8"))
    for img in images:
        hasher.update(img.tobytes())
    return hasher.hexdigest()[:24]


def _create_openai_app_from_batchers(
    batchers: List[DynamicBatcher],
    served_model_name: str,
) -> FastAPI:
    if not batchers:
        raise ValueError("At least one batcher is required")

    rr_counter = itertools.count()

    def pick_batcher() -> DynamicBatcher:
        idx = next(rr_counter) % len(batchers)
        return batchers[idx]

    def on_batcher_event(request_id: str, stage: str, extra: Dict[str, Any]) -> None:
        if stage == "inference_enqueued":
            _append_live_log(request_id, stage, "Added to batch queue", **extra)
        elif stage == "inference_dequeued":
            _append_live_log(request_id, stage, "Dequeued by worker", **extra)
        elif stage == "inference_generate_start":
            _append_live_log(request_id, stage, "Model generate started", **extra)
        elif stage == "inference_generate_done":
            _append_live_log(request_id, stage, "Model generate finished", **extra)
        elif stage == "inference_generate_error":
            _append_live_log(request_id, stage, "Model generate failed", **extra)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        for batcher in batchers:
            await batcher.start()
        try:
            yield
        finally:
            for batcher in batchers:
                await batcher.stop()

    app = FastAPI(title="JanusVLN OpenAI Compatible Gateway", version="0.1.0", lifespan=lifespan)
    ui_html_path = Path(__file__).parent / "static" / "index.html"

    @app.get("/", response_class=HTMLResponse)
    async def index_page():
        return ui_html_path.read_text(encoding="utf-8")

    @app.get("/ui", response_class=HTMLResponse)
    async def ui_page():
        return ui_html_path.read_text(encoding="utf-8")

    @app.get("/healthz")
    async def healthz():
        worker_stats = [b.status_snapshot() for b in batchers]
        all_alive = all(s.get("worker_alive") for s in worker_stats)
        return {
            "status": "ok" if all_alive else "degraded",
            "workers": len(batchers),
            "worker_stats": worker_stats,
        }

    @app.get("/v1/models")
    async def list_models():
        return {
            "object": "list",
            "data": [ModelCard(id=served_model_name).model_dump()],
        }

    @app.get("/v1/debug/logs/{request_id}")
    async def request_logs(request_id: str):
        bucket = _LIVE_LOGS.get(request_id)
        if bucket is None:
            return {
                "request_id": request_id,
                "found": False,
                "done": True,
                "error": "request_id not found",
                "events": [],
            }
        return {
            "request_id": request_id,
            "found": True,
            "done": bucket["done"],
            "error": bucket["error"],
            "events": bucket["events"],
            "updated": bucket["updated"],
        }

    @app.post("/v1/chat/completions")
    async def chat_completions(req: ChatCompletionRequest):
        request_id = (req.client_request_id or "").strip() or f"req-{uuid.uuid4().hex[:24]}"
        _append_live_log(request_id, "request_received", "Request received")

        t0 = time.perf_counter()
        if req.model != served_model_name:
            _append_live_log(request_id, "request_rejected", "Unknown model", model=req.model)
            _finish_live_log(request_id, error=f"Unknown model: {req.model}")
            raise HTTPException(status_code=404, detail=f"Unknown model: {req.model}")
        if req.stream:
            _append_live_log(request_id, "request_rejected", "stream=true is not supported")
            _finish_live_log(request_id, error="stream=true is not supported yet")
            raise HTTPException(status_code=400, detail="stream=true is not supported yet")
        if req.n != 1:
            _append_live_log(request_id, "request_rejected", "n must be 1", n=req.n)
            _finish_live_log(request_id, error="Only n=1 is supported")
            raise HTTPException(status_code=400, detail="Only n=1 is supported")

        t_extract_start = time.perf_counter()
        _append_live_log(request_id, "extract_input_start", "Start parsing user messages")
        try:
            task, images = await _extract_task_and_images(
                req.messages,
                strict_single_turn=req.strict_single_turn,
            )
        except (ValueError, httpx.HTTPError) as exc:
            _append_live_log(
                request_id,
                "extract_input_error",
                "Failed to parse task/images",
                error=str(exc),
            )
            _finish_live_log(request_id, error=f"Invalid input: {exc}")
            raise HTTPException(status_code=400, detail=f"Invalid input: {exc}") from exc
        t_extract_end = time.perf_counter()
        _append_live_log(
            request_id,
            "extract_input_done",
            "Parsed task and images",
            elapsed_ms=round((t_extract_end - t_extract_start) * 1000.0, 3),
            images_count=len(images),
            task_chars=len(task),
        )
        if not task:
            _finish_live_log(request_id, error="No user text found in messages")
            raise HTTPException(status_code=400, detail="No user text found in messages")
        if not images:
            _finish_live_log(request_id, error="No input images found in messages")
            raise HTTPException(status_code=400, detail="No input images found in messages")

        t_fp_start = time.perf_counter()
        _append_live_log(request_id, "fingerprint_start", "Start building input fingerprint")
        input_fingerprint = _build_input_fingerprint(
            model=req.model,
            strict_single_turn=req.strict_single_turn,
            task=task,
            images=images,
            temperature=req.temperature,
            top_p=req.top_p,
            max_tokens=req.max_tokens,
        )
        t_fp_end = time.perf_counter()
        _append_live_log(
            request_id,
            "fingerprint_done",
            "Input fingerprint ready",
            elapsed_ms=round((t_fp_end - t_fp_start) * 1000.0, 3),
            input_fingerprint=input_fingerprint,
        )

        infer_req = InferenceInput(
            request_id=request_id,
            task=task,
            observations=images,
            gen_kwargs={
                "temperature": req.temperature if req.temperature is not None else 0,
                "top_p": req.top_p,
                "max_new_tokens": req.max_tokens if req.max_tokens is not None else 24,
                "num_beams": 1,
            },
        )

        batcher = pick_batcher()
        queue_size_before = batcher.status_snapshot().get("queue_size", 0)
        t_infer_start = time.perf_counter()
        _append_live_log(
            request_id,
            "inference_queued",
            "Request enqueued for generation",
            queue_size_before=queue_size_before,
            request_timeout_s=batcher.request_timeout_s,
        )
        try:
            answer = await batcher.generate(infer_req)
        except RuntimeError as exc:
            msg = str(exc)
            if "Batch worker is not running" in msg:
                _append_live_log(request_id, "worker_unavailable", "Batch worker is unavailable", error=msg)
                _finish_live_log(request_id, error=msg)
                raise HTTPException(status_code=500, detail=msg) from exc
            if "Request queue is full" in msg:
                _finish_live_log(request_id, error=msg)
                raise HTTPException(status_code=429, detail=msg) from exc
            _finish_live_log(request_id, error=msg)
            raise HTTPException(status_code=500, detail=msg) from exc
        except asyncio.TimeoutError as exc:
            waited_s = time.perf_counter() - t_infer_start
            _append_live_log(
                request_id,
                "inference_timeout",
                "Inference timeout",
                waited_s=round(waited_s, 3),
                queue_before=queue_size_before,
                request_timeout_s=batcher.request_timeout_s,
            )
            _finish_live_log(
                request_id,
                error=(
                    f"Inference timeout after {batcher.request_timeout_s:.1f}s "
                    f"(waited {waited_s:.1f}s, queue_before={queue_size_before})"
                ),
            )
            raise HTTPException(
                status_code=504,
                detail=(
                    f"Inference timeout after {batcher.request_timeout_s:.1f}s "
                    f"(waited {waited_s:.1f}s, queue_before={queue_size_before})"
                ),
            ) from exc
        except Exception as exc:
            _finish_live_log(request_id, error=f"Inference failed: {exc}")
            raise HTTPException(status_code=500, detail=f"Inference failed: {exc}") from exc
        t_infer_end = time.perf_counter()
        _append_live_log(
            request_id,
            "inference_done",
            "Inference finished",
            elapsed_ms=round((t_infer_end - t_infer_start) * 1000.0, 3),
        )

        created = int(time.time())
        response = {
            "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
            "object": "chat.completion",
            "created": created,
            "model": served_model_name,
            "strict_single_turn": req.strict_single_turn,
            "request_id": request_id,
            "input_fingerprint": input_fingerprint,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": answer},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
            },
        }

        if req.debug_timing:
            t_end = time.perf_counter()
            response["debug_timing"] = {
                "queue_size_before": queue_size_before,
                "request_timeout_s": batcher.request_timeout_s,
                "images_count": len(images),
                "task_chars": len(task),
                "server_timing_ms": {
                    "extract_task_and_images": round((t_extract_end - t_extract_start) * 1000.0, 3),
                    "build_fingerprint": round((t_fp_end - t_fp_start) * 1000.0, 3),
                    "enqueue_wait_and_generate": round((t_infer_end - t_infer_start) * 1000.0, 3),
                    "total": round((t_end - t0) * 1000.0, 3),
                },
            }

        _append_live_log(request_id, "response_ready", "Response returned to client")
        _finish_live_log(request_id, error=None)

        return response

    return app


def create_openai_app(
    engine: JanusVLNInferenceEngine,
    served_model_name: str,
    max_batch_size: int,
    batch_wait_ms: int,
    max_queue_size: int,
    request_timeout_s: float = 600.0,
) -> FastAPI:
    def event_callback(request_id: str, stage: str, extra: Dict[str, Any]) -> None:
        if stage == "inference_enqueued":
            _append_live_log(request_id, stage, "Added to batch queue", **extra)
        elif stage == "inference_dequeued":
            _append_live_log(request_id, stage, "Dequeued by worker", **extra)
        elif stage == "inference_generate_start":
            _append_live_log(request_id, stage, "Model generate started", **extra)
        elif stage == "inference_generate_done":
            _append_live_log(request_id, stage, "Model generate finished", **extra)
        elif stage == "inference_generate_error":
            _append_live_log(request_id, stage, "Model generate failed", **extra)

    batcher = DynamicBatcher(
        engine=engine,
        max_batch_size=max_batch_size,
        batch_wait_ms=batch_wait_ms,
        max_queue_size=max_queue_size,
        request_timeout_s=request_timeout_s,
        on_event=event_callback,
    )
    return _create_openai_app_from_batchers([batcher], served_model_name)


def create_openai_app_multi(
    engines: List[JanusVLNInferenceEngine],
    served_model_name: str,
    max_batch_size: int,
    batch_wait_ms: int,
    max_queue_size: int,
    request_timeout_s: float = 600.0,
) -> FastAPI:
    def event_callback(request_id: str, stage: str, extra: Dict[str, Any]) -> None:
        if stage == "inference_enqueued":
            _append_live_log(request_id, stage, "Added to batch queue", **extra)
        elif stage == "inference_dequeued":
            _append_live_log(request_id, stage, "Dequeued by worker", **extra)
        elif stage == "inference_generate_start":
            _append_live_log(request_id, stage, "Model generate started", **extra)
        elif stage == "inference_generate_done":
            _append_live_log(request_id, stage, "Model generate finished", **extra)
        elif stage == "inference_generate_error":
            _append_live_log(request_id, stage, "Model generate failed", **extra)

    batchers = [
        DynamicBatcher(
            engine=engine,
            max_batch_size=max_batch_size,
            batch_wait_ms=batch_wait_ms,
            max_queue_size=max_queue_size,
            request_timeout_s=request_timeout_s,
            on_event=event_callback,
        )
        for engine in engines
    ]
    return _create_openai_app_from_batchers(batchers, served_model_name)
