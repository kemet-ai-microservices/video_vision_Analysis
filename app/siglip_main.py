"""FastAPI service for SigLIP2 image / text embeddings.

Used by the enhanced keyframe extractors (video_processing/enhanced): frame
embeddings for duplicate / repeated-angle detection and, together with the
text embeddings of the view prompts, the content-vs-camera score.

Concurrency
-----------
Same dynamic micro-batching as the caption and XCLIP services (see
``app.batching``). Decoding and SigLIP preprocessing (resize, patchify) run per
request in the thread pool, in parallel. Every image is then queued on its own,
so one GPU batch of up to ``SIGLIP_MAX_BATCH_SIZE`` images can mix images from
several requests; the results are split back per request. A request is queued
all-or-nothing: when the queue cannot hold all its images
(``SIGLIP_MAX_QUEUE``), it gets 503 + ``Retry-After`` so clients back off. If a
batched pass fails (e.g. CUDA OOM), that batch is retried one image at a time.

Embeddings are L2-normalised float vectors; cosine similarity is a dot product.
"""

from __future__ import annotations

import asyncio
import base64
import os
import sys
import threading
from contextlib import asynccontextmanager
from io import BytesIO

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from loguru import logger
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field

if "torchaudio" not in sys.modules:
    try:  # a torchaudio built for another torch breaks transformers
        import torchaudio  # noqa: F401
    except Exception:  # noqa: BLE001
        sys.modules["torchaudio"] = None

import torch  # noqa: E402
from transformers import AutoModel, AutoProcessor  # noqa: E402

from app.batching import (  # noqa: E402
    MicroBatcher,
    QueueFullError,
    env_float,
    env_int,
    release_exception,
    release_torch_memory,
)

MAX_IMAGES_PER_REQUEST = env_int("SIGLIP_MAX_IMAGES_PER_REQUEST", 256)
MAX_TEXTS_PER_REQUEST = 1024
TEXT_MAX_LENGTH = 64  # SigLIP2 was trained with 64 text tokens
ENCODINGS = ("f16_b64", "f32_b64", "json")

# One preprocessed image: the processor's tensors with a batch dim of 1.
ImageInputs = dict[str, torch.Tensor]


class SiglipEngine:
    def __init__(self) -> None:
        self.model_path = os.environ.get(
            "SIGLIP_MODEL_PATH", "google/siglip2-base-patch16-naflex"
        )
        self.device = os.environ.get("SIGLIP_DEVICE", "cuda")
        self.processor = None
        self.model = None
        self.dtype = torch.float32
        self.dim = 0
        # image batches (batcher thread) and text requests (thread pool) never
        # run a forward pass at the same time
        self.gpu_lock = threading.Lock()

    @property
    def ready(self) -> bool:
        return self.model is not None

    def load(self) -> None:
        if self.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(
                "SIGLIP_DEVICE requests CUDA, but PyTorch cannot see an NVIDIA GPU"
            )
        self.dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        logger.info("Loading SigLIP model {} on {} ({})", self.model_path, self.device, self.dtype)
        self.processor = AutoProcessor.from_pretrained(self.model_path)
        self.model = AutoModel.from_pretrained(
            self.model_path, dtype=self.dtype, device_map=self.device
        ).eval()
        self.dim = int(self.model.config.vision_config.hidden_size)
        # warm-up: first CUDA call is slow, do it before reporting ready
        self.embed_text(["warm-up"])
        self.embed_batch(self.preprocess([Image.new("RGB", (64, 64))]))
        logger.success("SigLIP model loaded (dim={})", self.dim)

    def unload(self) -> None:
        self.model = None
        self.processor = None
        self._empty_cache()

    @staticmethod
    def _empty_cache() -> None:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @staticmethod
    def _pooled(out):
        return getattr(out, "pooler_output", out)

    # -- request threads (CPU) ------------------------------------------------
    def preprocess(self, images: list[Image.Image]) -> list[ImageInputs]:
        """PIL images -> one CPU tensor dict per image (naflex pads every image
        to the same number of patches, so images from different requests
        concatenate into one batch)."""
        inputs = dict(self.processor(images=images, return_tensors="pt"))
        return [{k: v[i:i + 1] for k, v in inputs.items()} for i in range(len(images))]

    # -- GPU ----------------------------------------------------------------------
    def _forward_images(self, items: list[ImageInputs]) -> np.ndarray:
        batch = {}
        for k in items[0]:
            v = torch.cat([item[k] for item in items]).to(self.device, non_blocking=True)
            batch[k] = v.to(self.dtype) if v.is_floating_point() else v
        with self.gpu_lock, torch.inference_mode():
            e = self._pooled(self.model.get_image_features(**batch)).float()
            return torch.nn.functional.normalize(e, dim=-1).cpu().numpy()

    def embed_batch(self, items: list[ImageInputs]) -> list[np.ndarray | BaseException]:
        """Called from the batcher's worker thread (one batch at a time)."""
        if self.model is None or self.processor is None:
            raise RuntimeError("SigLIP model is not loaded")
        try:
            return list(self._forward_images(items))
        except Exception as exc:  # noqa: BLE001 - fall back to one by one
            release_exception(exc)
            if len(items) == 1:
                return [exc]
            logger.warning(
                "Batched SigLIP of {} images failed ({}: {}); retrying one by one",
                len(items), type(exc).__name__, exc,
            )
        # Outside the except block, so the failed batch's tensors are gone.
        self._empty_cache()

        results: list[np.ndarray | BaseException] = []
        for item in items:
            try:
                results.append(self._forward_images([item])[0])
            except Exception as exc:  # noqa: BLE001 - reported per image
                results.append(release_exception(exc))
            if isinstance(results[-1], BaseException):
                self._empty_cache()
        return results

    def embed_text(self, texts: list[str]) -> np.ndarray:
        if self.model is None or self.processor is None:
            raise RuntimeError("SigLIP model is not loaded")
        inputs = self.processor(
            text=texts, return_tensors="pt", padding="max_length",
            max_length=TEXT_MAX_LENGTH, truncation=True,
        ).to(self.device)
        with self.gpu_lock, torch.inference_mode():
            e = self._pooled(self.model.get_text_features(**inputs)).float()
            return torch.nn.functional.normalize(e, dim=-1).cpu().numpy()


engine = SiglipEngine()
# Batch size and queue are counted in images, not requests.
batcher: MicroBatcher[ImageInputs, np.ndarray] = MicroBatcher(
    name="siglip",
    process_batch=engine.embed_batch,
    max_batch_size=env_int("SIGLIP_MAX_BATCH_SIZE", 128),
    max_wait_ms=env_float("SIGLIP_BATCH_WAIT_MS", 10),
    max_queue=env_int("SIGLIP_MAX_QUEUE", 4096),
    on_idle=release_torch_memory,
)


@asynccontextmanager
async def lifespan(_: FastAPI):
    await run_in_threadpool(engine.load)
    batcher.start()
    yield
    await batcher.stop()
    engine.unload()


app = FastAPI(
    title="SigLIP Embedding Service",
    version="1.1.0",
    lifespan=lifespan,
)


def _pack(emb: np.ndarray, encoding: str) -> dict:
    out = {"count": int(emb.shape[0]), "dim": int(emb.shape[1]), "encoding": encoding}
    if encoding == "json":
        out["embeddings"] = np.round(emb, 6).tolist()
    else:
        dtype = "<f2" if encoding == "f16_b64" else "<f4"
        out["dtype"] = "float16" if encoding == "f16_b64" else "float32"
        out["embeddings_b64"] = base64.b64encode(emb.astype(dtype).tobytes()).decode()
    return out


def _check_encoding(encoding: str) -> None:
    if encoding not in ENCODINGS:
        raise HTTPException(400, f"encoding must be one of {', '.join(ENCODINGS)}")


def _decode(raws: list[bytes]) -> list[Image.Image]:
    images = []
    try:
        for raw in raws:
            if not raw:
                raise HTTPException(400, "An uploaded image is empty")
            with Image.open(BytesIO(raw)) as im:
                images.append(im.convert("RGB"))
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(400, f"Invalid image: {exc}") from exc
    return images


def _decode_and_preprocess(raws: list[bytes]) -> list[ImageInputs]:
    images = _decode(raws)
    try:
        return engine.preprocess(images)
    finally:
        for im in images:
            im.close()


@app.get("/health")
async def health() -> dict:
    image_processor = getattr(engine.processor, "image_processor", None)
    return {
        "status": "ok",
        "service": "siglip",
        "model": engine.model_path,
        "device": engine.device,
        "dtype": str(engine.dtype).replace("torch.", ""),
        "dim": engine.dim,
        # clients resize frames to the naflex target size themselves and send
        # them losslessly (PNG/WebP): JPEG artifacts shift the vectors
        "patch_size": getattr(image_processor, "patch_size", None),
        "max_num_patches": getattr(image_processor, "max_num_patches", None),
        "ready": engine.ready,
        "max_images_per_request": MAX_IMAGES_PER_REQUEST,
        "batching": batcher.stats(),
    }


@app.post("/v1/embed/images")
async def embed_images(
    images: list[UploadFile] = File(...),
    encoding: str = Form("f16_b64"),
) -> dict:
    """Multipart ``images`` (PNG/WebP/JPEG...) -> one unit-norm vector per
    image, in upload order. Lossy formats change the vectors noticeably
    (JPEG q85: cosine ~0.9 to the original); send PNG or lossless WebP."""
    if not engine.ready:
        raise HTTPException(503, "SigLIP model is not loaded yet")
    _check_encoding(encoding)
    if not 1 <= len(images) <= MAX_IMAGES_PER_REQUEST:
        raise HTTPException(400, f"Send between 1 and {MAX_IMAGES_PER_REQUEST} images")
    if len(images) > batcher.max_queue:
        raise HTTPException(400, f"Send at most {batcher.max_queue} images (SIGLIP_MAX_QUEUE)")

    raws = [await upload.read() for upload in images]
    items = await run_in_threadpool(_decode_and_preprocess, raws)
    del raws
    try:
        rows = await batcher.submit_many(items)
    except QueueFullError as exc:
        raise HTTPException(503, str(exc), headers={"Retry-After": "2"}) from exc
    return {**_pack(np.stack(rows), encoding), "model": engine.model_path}


class TextRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=MAX_TEXTS_PER_REQUEST)
    encoding: str = "f16_b64"


@app.post("/v1/embed/text")
async def embed_text(req: TextRequest) -> dict:
    """JSON ``{"texts": [...]}`` -> one unit-norm vector per text (same space
    as the image vectors: image @ text.T gives the zero-shot similarity)."""
    if not engine.ready:
        raise HTTPException(503, "SigLIP model is not loaded yet")
    _check_encoding(req.encoding)
    if not all(isinstance(t, str) and t.strip() for t in req.texts):
        raise HTTPException(400, "texts must be non-empty strings")
    emb = await run_in_threadpool(engine.embed_text, req.texts)
    return {**_pack(emb, req.encoding), "model": engine.model_path}
