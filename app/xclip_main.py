"""FastAPI service for XCLIP zero-shot video-frame classification."""

from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from dataclasses import dataclass
from io import BytesIO

import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from loguru import logger
from PIL import Image, UnidentifiedImageError
from transformers import XCLIPModel, XCLIPProcessor

from app.batching import (
    MicroBatcher,
    QueueFullError,
    env_float,
    env_int,
    release_exception,
    release_torch_memory,
)

ClassifyResult = tuple[str, dict[str, float]]


@dataclass
class XCLIPRequest:
    frames: list[Image.Image]
    labels: list[str]


class XCLIPEngine:
    def __init__(self) -> None:
        self.model_path = os.environ.get(
            "XCLIP_MODEL_PATH", "microsoft/xclip-base-patch32"
        )
        self.device = os.environ.get("XCLIP_DEVICE", "cuda")
        self.processor: XCLIPProcessor | None = None
        self.model: XCLIPModel | None = None
        self.num_frames = 8

    def load(self) -> None:
        if self.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(
                "XCLIP_DEVICE requests CUDA, but PyTorch cannot see an NVIDIA GPU"
            )

        logger.info("Loading XCLIP model {} on {}", self.model_path, self.device)
        self.processor = XCLIPProcessor.from_pretrained(self.model_path)
        self.model = XCLIPModel.from_pretrained(self.model_path)
        self.model.to(self.device)
        self.model.eval()
        self.num_frames = int(self.model.config.vision_config.num_frames)
        logger.success("XCLIP model loaded (expects {} frames per clip)", self.num_frames)

    def _resample(self, frames: list[Image.Image]) -> list[Image.Image]:
        """Uniformly sample/repeat frames to the fixed count the model needs."""
        count = len(frames)
        if count == self.num_frames:
            return frames
        return [
            frames[min(count - 1, int(i * count / self.num_frames))]
            for i in range(self.num_frames)
        ]

    def _forward(self, requests: list[XCLIPRequest]) -> list[ClassifyResult]:
        """One forward pass for a batch of clips (frames resampled to num_frames).

        Label sets are merged; X-CLIP scores each (video, label) pair
        independently, so a softmax over just a request's own labels gives the
        same result as running it alone.
        """
        assert self.model is not None and self.processor is not None
        union: dict[str, int] = {}
        for request in requests:
            for label in request.labels:
                union.setdefault(label, len(union))
        all_labels = list(union)

        video_inputs = self.processor.image_processor(
            [self._resample(request.frames) for request in requests], return_tensors="pt"
        )
        text_inputs = self.processor.tokenizer(
            all_labels, return_tensors="pt", padding=True
        )
        inputs = {
            **{key: value.to(self.device) for key, value in video_inputs.items()},
            **{key: value.to(self.device) for key, value in text_inputs.items()},
        }
        with torch.inference_mode():
            logits = self.model(**inputs).logits_per_video.float().cpu()

        results: list[ClassifyResult] = []
        for row, request in zip(logits, requests):
            indices = torch.tensor([union[label] for label in request.labels])
            probabilities = row[indices].softmax(dim=0)
            best_index = int(probabilities.argmax().item())
            scores = {
                label: round(float(probabilities[index].item()), 4)
                for index, label in enumerate(request.labels)
            }
            results.append((request.labels[best_index], scores))
        return results

    def classify_batch(
        self, requests: list[XCLIPRequest]
    ) -> list[ClassifyResult | BaseException]:
        """Called from the batcher's worker thread (one batch at a time)."""
        if self.model is None or self.processor is None:
            raise RuntimeError("XCLIP model is not loaded")

        # Frames are resampled to a fixed count, so all requests share one pass.
        try:
            return list(self._forward(requests))
        except Exception as exc:  # noqa: BLE001 - fall back to sequential
            release_exception(exc)
            if len(requests) == 1:
                return [exc]
            logger.warning(
                "Batched XCLIP of {} failed ({}); retrying one by one",
                len(requests), exc,
            )
        # Outside the except block, so the failed batch's tensors are gone.
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        results: list[ClassifyResult | BaseException] = []
        for request in requests:
            try:
                results.append(self._forward([request])[0])
            except Exception as exc:  # noqa: BLE001 - reported per request
                results.append(release_exception(exc))
        return results

    def unload(self) -> None:
        self.model = None
        self.processor = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


engine = XCLIPEngine()
batcher: MicroBatcher[XCLIPRequest, ClassifyResult] = MicroBatcher(
    name="xclip",
    process_batch=engine.classify_batch,
    max_batch_size=env_int("XCLIP_MAX_BATCH_SIZE", 8),
    max_wait_ms=env_float("XCLIP_BATCH_WAIT_MS", 20),
    max_queue=env_int("XCLIP_MAX_QUEUE", 128),
    on_idle=release_torch_memory,
)


@asynccontextmanager
async def lifespan(_: FastAPI):
    engine.load()
    batcher.start()
    yield
    await batcher.stop()
    engine.unload()


app = FastAPI(
    title="XCLIP Classification Service",
    version="1.1.0",
    lifespan=lifespan,
)


@app.get("/health")
async def health() -> dict:
    return {
        "status": "ok",
        "service": "xclip",
        "model": engine.model_path,
        "device": engine.device,
        "ready": engine.model is not None,
        "batching": batcher.stats(),
    }


@app.post("/v1/classify")
async def classify(
    frames: list[UploadFile] = File(...),
    labels: str = Form(...),
) -> dict:
    if not 1 <= len(frames) <= 32:
        raise HTTPException(400, "Send between 1 and 32 sampled frames")

    try:
        parsed_labels = json.loads(labels)
        if (
            not isinstance(parsed_labels, list)
            or not parsed_labels
            or not all(isinstance(label, str) and label for label in parsed_labels)
        ):
            raise ValueError
    except (json.JSONDecodeError, ValueError, TypeError) as exc:
        raise HTTPException(
            400, "labels must be a non-empty JSON array of strings"
        ) from exc

    raw_frames = [await upload.read() for upload in frames]
    try:
        decoded_frames = await run_in_threadpool(_decode_frames, raw_frames)
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(400, f"Invalid frame image: {exc}") from exc

    try:
        label, scores = await batcher.submit(
            XCLIPRequest(decoded_frames, parsed_labels)
        )
    except QueueFullError as exc:
        raise HTTPException(503, str(exc), headers={"Retry-After": "2"}) from exc
    # Frames are not closed here: if this client disconnects mid-batch the
    # worker may still be reading them. They are in-memory and freed by GC.

    return {"label": label, "scores": scores, "frames_processed": len(frames)}


def _decode_frames(raw_frames: list[bytes]) -> list[Image.Image]:
    decoded: list[Image.Image] = []
    try:
        for raw in raw_frames:
            with Image.open(BytesIO(raw)) as image:
                decoded.append(image.convert("RGB"))
    except Exception:
        for image in decoded:
            image.close()
        raise
    return decoded
