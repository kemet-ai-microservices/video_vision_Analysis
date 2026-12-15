"""FastAPI service for MiniCPM-V captioning of images and videos.

``POST /v1/caption`` takes either an ``image`` or a ``video`` upload.

* Images: concurrent requests are dynamically micro-batched (see
  ``app.batching``) and run as one padded ``generate`` call per batch. If a
  batched call fails (e.g. CUDA OOM), that batch falls back to captioning one
  image at a time, so a request never fails just because it was batched.
* Videos: the video is split into ``chunk_seconds`` pieces (like
  ``video_process/video_caption.py``); each piece is decoded with decord and
  queued as one video prompt. Video chunks are batched the same way as images
  (one padded ``generate`` per batch, grouped by ``downsample_mode``), with the
  same one-by-one fallback. Chunks from one video and from different videos
  can share a batch. Each video keeps at most ``CAPTION_VIDEO_CHUNKS_IN_FLIGHT``
  decoded chunks queued at once, which bounds RAM use.
"""

from __future__ import annotations

import asyncio
import os
import shutil
import tempfile
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from loguru import logger
from transformers import AutoModelForImageTextToText, AutoProcessor

from app.batching import (
    MicroBatcher,
    QueueFullError,
    env_float,
    env_int,
    release_exception,
    release_torch_memory,
)
from app.video_utils import VideoClip, VideoFile, plan_chunks, to_srt

DEFAULT_IMAGE_PROMPT = "Describe the image in detail."
DEFAULT_VIDEO_PROMPT = (
    "Describe this video in detail. Follow the timeline and focus on on-screen "
    "text, interface changes, main actions, and scene changes."
)


@dataclass
class CaptionRequest:
    prompt: str
    max_new_tokens: int
    image_path: str | None = None
    video: VideoClip | None = None
    downsample_mode: str = "16x"

    @property
    def is_video(self) -> bool:
        return self.video is not None


class MiniCPMCaptionEngine:
    def __init__(self) -> None:
        self.model_path = os.environ.get(
            "CAPTION_MODEL_PATH", "openbmb/MiniCPM-V-4.6"
        )
        self.model_name = os.environ.get("CAPTION_MODEL_NAME", "MiniCPM")
        self.max_slice_nums = env_int("CAPTION_MAX_SLICE_NUMS", 36)
        self.processor = None
        self.model = None

    def load(self) -> None:
        logger.info("Loading MiniCPM caption model: {}", self.model_path)
        self.processor = AutoProcessor.from_pretrained(self.model_path)
        # Decoder-only generation needs left padding for batched prompts.
        tokenizer = getattr(self.processor, "tokenizer", None)
        if tokenizer is not None:
            tokenizer.padding_side = "left"
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
        self.model = AutoModelForImageTextToText.from_pretrained(
            self.model_path,
            dtype="auto",
            device_map=os.environ.get("CAPTION_DEVICE_MAP", "auto"),
        )
        self.model.eval()
        logger.success("MiniCPM caption model loaded on {}", self.model.device)

    def sample_frames(self, **kwargs):
        """MiniCPM's own frame sampler (1 fps, capped at max_num_frames)."""
        return self.processor.video_processor.sample_frames(**kwargs)

    # ------------------------------------------------------------ generation
    def _decode(self, inputs, generated_ids, requests: list[CaptionRequest]) -> list[str]:
        # Left padding => every prompt row has the same length.
        prompt_length = inputs.input_ids.shape[1]
        trimmed = [
            output_ids[prompt_length : prompt_length + request.max_new_tokens]
            for output_ids, request in zip(generated_ids, requests)
        ]
        outputs = self.processor.batch_decode(
            trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        return [output.strip() for output in outputs]

    def _generate_images(self, requests: list[CaptionRequest]) -> list[str]:
        if self.model is None or self.processor is None:
            raise RuntimeError("MiniCPM caption model is not loaded")

        conversations = [
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "url": request.image_path},
                        {"type": "text", "text": request.prompt},
                    ],
                }
            ]
            for request in requests
        ]
        batched = len(conversations) > 1
        inputs = self.processor.apply_chat_template(
            conversations if batched else conversations[0],
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
            processor_kwargs={
                "padding": batched,
                "max_slice_nums": self.max_slice_nums,
            },
        ).to(self.model.device, dtype=self.model.dtype)

        max_new_tokens = max(request.max_new_tokens for request in requests)
        with torch.inference_mode():
            generated_ids = self.model.generate(
                **inputs, max_new_tokens=max_new_tokens
            )
        return self._decode(inputs, generated_ids, requests)

    def _generate_videos(self, requests: list[CaptionRequest]) -> list[str]:
        """One padded generate for video chunks that share a downsample_mode."""
        if self.model is None or self.processor is None:
            raise RuntimeError("MiniCPM caption model is not loaded")
        downsample_mode = requests[0].downsample_mode
        assert all(r.downsample_mode == downsample_mode for r in requests)

        # Frames are already decoded, so render the prompt text first and
        # hand the frames + metadata to the processor directly.
        prompts = [
            self.processor.apply_chat_template(
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "video"},
                            {"type": "text", "text": request.prompt},
                        ],
                    }
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
            for request in requests
        ]
        batched = len(requests) > 1
        inputs = self.processor(
            text=prompts if batched else prompts[0],
            videos=[request.video.frames for request in requests],
            video_metadata=[request.video.metadata for request in requests],
            do_sample_frames=False,
            downsample_mode=downsample_mode,
            max_slice_nums=1,
            stack_frames=1,
            use_image_id=False,
            padding=batched,
            return_tensors="pt",
        ).to(self.model.device, dtype=self.model.dtype)

        max_new_tokens = max(request.max_new_tokens for request in requests)
        with torch.inference_mode():
            generated_ids = self.model.generate(
                **inputs,
                downsample_mode=downsample_mode,
                max_new_tokens=max_new_tokens,
            )
        return self._decode(inputs, generated_ids, requests)

    def _generate_one(self, request: CaptionRequest) -> str:
        if request.is_video:
            return self._generate_videos([request])[0]
        return self._generate_images([request])[0]

    # ------------------------------------------------------------ batching
    def caption_batch(
        self, requests: list[CaptionRequest]
    ) -> list[str | BaseException]:
        """Called from the batcher's worker thread (one batch at a time)."""
        results: list[str | BaseException | None] = [None] * len(requests)

        image_idx = []
        for i, request in enumerate(requests):
            if request.is_video:
                continue
            # A request whose client disconnected has already deleted its
            # temp file; skip it so it can't break the rest of the batch.
            if not Path(request.image_path or "").exists():
                results[i] = FileNotFoundError("request cancelled")
            else:
                image_idx.append(i)

        # Groups that can share one padded generate: all images, and video
        # chunks with the same downsample_mode.
        groups: list[tuple[str, list[int]]] = [("images", image_idx)]
        video_groups: dict[str, list[int]] = {}
        for i, request in enumerate(requests):
            if request.is_video:
                video_groups.setdefault(request.downsample_mode, []).append(i)
        groups += [(f"{mode} video chunks", idx) for mode, idx in video_groups.items()]

        for label, idx in groups:
            if len(idx) < 2:
                continue
            batch = [requests[i] for i in idx]
            failed = False
            try:
                outputs = (
                    self._generate_videos(batch) if batch[0].is_video
                    else self._generate_images(batch)
                )
                for i, output in zip(idx, outputs):
                    results[i] = output
            except Exception as exc:  # noqa: BLE001 - fall back to sequential
                logger.warning(
                    "Batched caption of {} {} failed ({}: {}); retrying one by one",
                    len(idx), label, type(exc).__name__, exc,
                )
                release_exception(exc)
                failed = True
            # Outside the except block, so the failed batch's tensors are
            # really gone before the one-by-one retry.
            if failed:
                self._empty_cache()

        # Anything not done yet (singletons and fallbacks): one per generate.
        for i, request in enumerate(requests):
            if results[i] is not None:
                continue
            try:
                results[i] = self._generate_one(request)
            except Exception as exc:  # noqa: BLE001 - reported per request
                logger.exception(
                    "Caption failed for {}",
                    f"video chunk {request.video.start:.1f}-{request.video.end:.1f}s"
                    if request.is_video else request.image_path,
                )
                results[i] = release_exception(exc)
            if isinstance(results[i], BaseException):
                self._empty_cache()
        return results  # type: ignore[return-value]

    @staticmethod
    def _empty_cache() -> None:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def unload(self) -> None:
        self.model = None
        self.processor = None
        self._empty_cache()


engine = MiniCPMCaptionEngine()
batcher: MicroBatcher[CaptionRequest, str] = MicroBatcher(
    name="caption",
    process_batch=engine.caption_batch,
    max_batch_size=env_int("CAPTION_MAX_BATCH_SIZE", 4),
    max_wait_ms=env_float("CAPTION_BATCH_WAIT_MS", 50),
    max_queue=env_int("CAPTION_MAX_QUEUE", 64),
    on_idle=release_torch_memory,
)
MAX_VIDEO_SECONDS = env_float("CAPTION_MAX_VIDEO_SECONDS", 3600)
# Chunks of ONE video decoded and queued at the same time. Lets a single long
# video fill a batch while bounding RAM (each chunk holds its decoded frames).
VIDEO_CHUNKS_IN_FLIGHT = max(1, env_int("CAPTION_VIDEO_CHUNKS_IN_FLIGHT", batcher.max_batch_size))


@asynccontextmanager
async def lifespan(_: FastAPI):
    engine.load()
    batcher.start()
    yield
    await batcher.stop()
    engine.unload()


app = FastAPI(
    title="MiniCPM Caption Service",
    version="1.2.0",
    lifespan=lifespan,
)


@app.get("/health")
async def health() -> dict:
    device = str(engine.model.device) if engine.model is not None else None
    return {
        "status": "ok",
        "service": "minicpm-caption",
        "model": engine.model_path,
        "model_name": engine.model_name,
        "device": device,
        "ready": engine.model is not None,
        "inputs": ["image", "video"],
        "batching": batcher.stats(),
    }


async def _save_upload(upload: UploadFile, default_suffix: str) -> str:
    """Stream an upload to a temp file (videos can be large)."""
    suffix = Path(upload.filename or "").suffix or default_suffix
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temporary:
        await asyncio.to_thread(shutil.copyfileobj, upload.file, temporary, 1 << 20)
        path = temporary.name
    if Path(path).stat().st_size == 0:
        Path(path).unlink(missing_ok=True)
        raise HTTPException(400, "Uploaded file is empty")
    return path


async def _caption_image(path: str, prompt: str, max_new_tokens: int) -> dict:
    result = await batcher.submit(
        CaptionRequest(prompt=prompt, max_new_tokens=max_new_tokens, image_path=path)
    )
    return {"input_type": "image", "caption": result}


async def _caption_video(
    path: str,
    prompt: str,
    max_new_tokens: int,
    chunk_seconds: float,
    downsample_mode: str,
    max_num_frames: int,
) -> dict:
    try:
        video = await asyncio.to_thread(VideoFile, path)
    except Exception as exc:  # noqa: BLE001 - unreadable upload
        raise HTTPException(400, f"Could not read video: {exc}") from exc

    try:
        if video.duration > MAX_VIDEO_SECONDS:
            raise HTTPException(
                400,
                f"Video is {video.duration:.0f}s; the limit is {MAX_VIDEO_SECONDS:.0f}s",
            )
        chunks = plan_chunks(video.duration, chunk_seconds)
        in_flight = asyncio.Semaphore(VIDEO_CHUNKS_IN_FLIGHT)
        decode_lock = asyncio.Lock()  # decord readers are not thread-safe

        async def run_chunk(index: int, start: float, end: float) -> dict:
            async with in_flight:
                async with decode_lock:
                    clip = await asyncio.to_thread(
                        video.decode, start, end, engine.sample_frames, max_num_frames
                    )
                caption = await batcher.submit(
                    CaptionRequest(
                        prompt=prompt,
                        max_new_tokens=max_new_tokens,
                        video=clip,
                        downsample_mode=downsample_mode,
                    )
                )
            logger.info(
                "video chunk {}/{} {:.1f}-{:.1f}s captioned", index + 1, len(chunks), start, end
            )
            return {
                "index": index,
                "start": round(start, 3),
                "end": round(end, 3),
                "caption": caption,
            }

        tasks = [
            asyncio.create_task(run_chunk(i, start, end))
            for i, (start, end) in enumerate(chunks)
        ]
        try:
            segments = await asyncio.gather(*tasks)
        except BaseException:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise
    finally:
        video.close()

    return {
        "input_type": "video",
        "duration": round(video.duration, 3),
        "fps": round(video.fps, 3),
        "chunk_seconds": chunk_seconds,
        "caption": "\n\n".join(
            s["caption"] if len(segments) == 1
            else f"[{s['start']:.1f}s - {s['end']:.1f}s] {s['caption']}"
            for s in segments
        ),
        "segments": segments,
        "srt": to_srt(segments),
    }


@app.post("/v1/caption")
async def caption(
    image: UploadFile | None = File(None),
    video: UploadFile | None = File(None),
    prompt: str | None = Form(None),
    max_new_tokens: int = Form(2000),
    chunk_seconds: float = Form(30.0),
    downsample_mode: str = Form("16x"),
    max_num_frames: int = Form(128),
) -> dict:
    """Caption one image or one video (send exactly one of `image` / `video`)."""
    if (image is None) == (video is None):
        raise HTTPException(400, "Send exactly one file: either 'image' or 'video'")
    if prompt is not None and not prompt.strip():
        raise HTTPException(400, "prompt cannot be empty")
    if not 1 <= max_new_tokens <= 4096:
        raise HTTPException(400, "max_new_tokens must be between 1 and 4096")

    if video is not None:
        if not 5 <= chunk_seconds <= 600:
            raise HTTPException(400, "chunk_seconds must be between 5 and 600")
        if downsample_mode not in ("4x", "16x"):
            raise HTTPException(400, "downsample_mode must be '4x' or '16x'")
        if not 1 <= max_num_frames <= 256:
            raise HTTPException(400, "max_num_frames must be between 1 and 256")

    is_video = video is not None
    prompt = (prompt or "").strip() or (
        DEFAULT_VIDEO_PROMPT if is_video else DEFAULT_IMAGE_PROMPT
    )

    temporary_path = ""
    try:
        if is_video:
            temporary_path = await _save_upload(video, ".mp4")
            result = await _caption_video(
                temporary_path, prompt, max_new_tokens,
                chunk_seconds, downsample_mode, max_num_frames,
            )
        else:
            temporary_path = await _save_upload(image, ".jpg")
            result = await _caption_image(temporary_path, prompt, max_new_tokens)
    except QueueFullError as exc:
        raise HTTPException(503, str(exc), headers={"Retry-After": "5"}) from exc
    finally:
        if temporary_path:
            Path(temporary_path).unlink(missing_ok=True)

    return {
        **result,
        "model": engine.model_path,
        "model_name": engine.model_name,
    }


@app.post("/v1/caption/video")
async def caption_video(
    video: UploadFile = File(...),
    prompt: str | None = Form(None),
    max_new_tokens: int = Form(2000),
    chunk_seconds: float = Form(30.0),
    downsample_mode: str = Form("16x"),
    max_num_frames: int = Form(128),
) -> dict:
    """Same as /v1/caption with a `video` field; kept as an explicit route."""
    return await caption(
        image=None, video=video, prompt=prompt, max_new_tokens=max_new_tokens,
        chunk_seconds=chunk_seconds, downsample_mode=downsample_mode,
        max_num_frames=max_num_frames,
    )
