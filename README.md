# XCLIP and MiniCPM GPU services

These services run on the NVIDIA GPU machine. The Azure-side pipeline calls
them through HTTP, normally through reverse SSH tunnels on ports 8200 and 8300.

## Architecture

- `xclip-service` keeps XCLIP loaded on the GPU. The Azure client samples eight
  video frames locally and uploads only those JPEGs to `POST /v1/classify`.
- `minicpm-caption-service` keeps MiniCPM-V loaded on the GPU and accepts one
  keyframe or one video at `POST /v1/caption`.
- Both containers publish only on host loopback. They are not exposed to the
  public network.

## Start on the GPU machine

The machine needs Docker, the NVIDIA driver, and NVIDIA Container Toolkit.
Confirm Docker GPU access first:

```bash
docker run --rm --gpus all nvidia/cuda:12.8.0-base-ubuntu22.04 nvidia-smi
```

Create the environment file and set the two existing Hugging Face model cache
directories and snapshot revisions. Each model path must be the directory that
contains `blobs`, `refs`, and `snapshots`, not the snapshot directory itself:

```bash
cd /mnt/data/projects/video_process/caption_class_service
cp .env.example .env
```

If the models should share GPU 0, leave `XCLIP_GPU=0` and `CAPTION_GPU=0`.
When VRAM is insufficient, put them on different devices, for example
`XCLIP_GPU=0` and `CAPTION_GPU=1`. Remember that ASR and OCR also consume VRAM.

Build and start:

```bash
docker compose up -d --build
docker compose ps
docker compose logs -f xclip caption
```

Model startup may take several minutes. Test locally on the GPU machine:

```bash
curl http://127.0.0.1:8200/health
curl http://127.0.0.1:8300/health
```

Both responses must contain `"ready": true`.

## Connect the GPU machine to Azure

Run this on the GPU machine and keep it running:

```bash
ssh -i idraak_key.pem \
  -N \
  -o ExitOnForwardFailure=yes \
  -o ServerAliveInterval=30 \
  -o ServerAliveCountMax=3 \
  -R 8200:127.0.0.1:8200 \
  -R 8300:127.0.0.1:8300 \
  azureuser@4.232.128.6
```

ASR port 9009 and OCR port 8100 can be included in the same command when those
services are running on this GPU machine.

## Run the pipeline on Azure

Install only the CPU/client dependencies:

```bash
cd video_rag_local
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.azure.txt
sudo apt-get install -y tesseract-ocr ffmpeg
```

Test the tunneled endpoints:

```bash
curl http://127.0.0.1:8200/health
curl http://127.0.0.1:8300/health
```

Then run:

```bash
export XCLIP_URL=http://127.0.0.1:8200
export CAPTION_URL=http://127.0.0.1:8300
export ASR_URL=http://127.0.0.1:9009
export OCR_URL=http://127.0.0.1:8100

python video_pipeline.py --video /path/to/video.mp4 --out_dir output_results
```

If the Azure pipeline itself runs inside Docker, use host networking so its
`127.0.0.1` reaches the SSH tunnel bound on the Azure host:

```bash
docker run --network host ...
```

## API examples

Caption an image:

```bash
curl -X POST http://127.0.0.1:8300/v1/caption \
  -F 'image=@frame.jpg' \
  -F 'prompt=Describe the image in detail.'
```

Caption a video (same endpoint, send `video` instead of `image`; exactly one
of the two is required). Videos longer than `chunk_seconds` are split into
chunks, and each chunk is captioned separately:

```bash
curl -X POST http://127.0.0.1:8300/v1/caption \
  -F 'video=@clip.mp4' \
  -F 'chunk_seconds=30' \
  -F 'downsample_mode=16x'
```

`POST /v1/caption/video` does the same and takes only `video`. Video form
fields:

| Field | Default | Meaning |
|---|---|---|
| `prompt` | timeline-style video prompt | Instruction sent with every chunk. |
| `chunk_seconds` | 30 | Maximum chunk length (5–600). A last chunk shorter than 3s is merged into the previous one. |
| `downsample_mode` | `16x` | `16x` is faster and uses less memory; `4x` gives finer detail. |
| `max_num_frames` | 128 | Maximum frames per chunk. MiniCPM samples 1 frame per second. |
| `max_new_tokens` | 2000 | Maximum new tokens per chunk. |

The response contains `segments` (`index`, `start`, `end`, `caption`), a
combined `caption` with `[start - end]` prefixes, `srt` (the segments as an SRT
subtitle file), `duration` and `fps`. Frames are decoded with decord directly
from the upload, so no ffmpeg is needed in the image. Video chunks share the
image queue and are batched like images: one padded `generate` per batch, with
the same one-by-one fallback. Chunks from one video and from different videos
can share a batch. Chunks are grouped by `downsample_mode`, and images are
generated separately from videos. `CAPTION_MAX_VIDEO_SECONDS` (default 3600)
rejects longer videos.

XCLIP expects one or more multipart fields named `frames` plus `labels`, which
is a JSON array. The pipeline client creates this request automatically.

XCLIP always uses exactly 8 frames, because the checkpoint requires that
count. Requests with a different number of frames (1–32) are uniformly
sub-sampled or repeated to 8.

## Concurrency (dynamic batching, no vLLM)

Both services accept concurrent requests. One background worker per service
collects queued requests into a batch. It runs one GPU pass per batch: a padded
`generate` call for MiniCPM, and one forward pass for XCLIP with the label sets
merged (each request is still scored only against its own labels). While a
batch is running, new requests queue up and form the next batch. If a batched
call fails (for example CUDA OOM), that batch is retried one request at a time.

| Variable | Default | Meaning |
|---|---|---|
| `CAPTION_MAX_BATCH_SIZE` / `XCLIP_MAX_BATCH_SIZE` | 4 / 8 | Maximum requests per GPU pass. Lower it if you hit OOM. |
| `CAPTION_BATCH_WAIT_MS` / `XCLIP_BATCH_WAIT_MS` | 50 / 20 | How long the worker waits for a batch to fill once the first request arrives. |
| `CAPTION_MAX_QUEUE` / `XCLIP_MAX_QUEUE` | 64 / 128 | Maximum pending requests. When the queue is full, the service returns `503` with `Retry-After`. |
| `CAPTION_VIDEO_CHUNKS_IN_FLIGHT` | = batch size | Chunks of one video that are decoded and queued at the same time. Each holds its frames in RAM (about 190 MB for 30 frames at 1080p). |
| `CAPTION_MAX_SLICE_NUMS` | 36 | MiniCPM image slicing (higher means more detail and more VRAM). |

`/health` reports the live queue depth under `batching`. Keep `--workers 1`:
extra workers would each load another copy of the model.

Measured on an RTX 3090 with 8 concurrent clients: captioning took 34s
sequentially and 7s concurrently, and XCLIP took 2.7s sequentially and 0.9s
concurrently. XCLIP scores are identical either way. MiniCPM samples by default
(`do_sample=true`), so caption wording varies between runs whether or not
requests are batched. With greedy decoding, batched and single outputs match
except for small drift late in long captions, caused by bf16 arithmetic.

## SigLIP embedding service (port 8500)

`siglip-service` keeps SigLIP2 (`google/siglip2-base-patch16-naflex`) loaded
and returns L2-normalised image and text embeddings in one vector space.

Settings in `.env`: `SIGLIP_HF_HUB` is the Hugging Face **hub** folder (the one
containing `models--google--siglip2-base-patch16-naflex`), because the snapshot
files link into the hub-wide `blobs/` folder. `SIGLIP_MODEL_REVISION` is the
snapshot id. `SIGLIP_GPU` and `SIGLIP_PORT` set the GPU and the port.

```bash
docker compose up -d --build siglip

# images: multipart field "images", up to 256 per request
curl -X POST http://127.0.0.1:8500/v1/embed/images \
  -F 'images=@a.png' -F 'images=@b.png' -F 'encoding=json'

# texts: same vector space as the images (image @ text.T = similarity)
curl -X POST http://127.0.0.1:8500/v1/embed/text \
  -H 'Content-Type: application/json' \
  -d '{"texts": ["a presentation slide", "a person talking to the camera"], "encoding": "json"}'
```

The response holds `count` and `dim` (768). With `encoding=json` it holds
`embeddings`. With `f16_b64` (the default) or `f32_b64` it holds
`embeddings_b64`: little-endian, row-major, `count x dim`. Send lossless images
(PNG or WebP), because JPEG artifacts move the vectors.

Batching uses the same `MicroBatcher` as the other services. The difference is
that SigLIP counts **images**, not requests. Each uploaded image is queued on
its own, so one GPU pass can mix images from several requests. A request's
images are queued all together or not at all. If a batched pass fails, that
batch is retried one image at a time. Text requests run directly and share a
GPU lock with the image batches.

| Variable | Default | Meaning |
|---|---|---|
| `SIGLIP_MAX_BATCH_SIZE` | 128 | Maximum images per GPU pass. |
| `SIGLIP_BATCH_WAIT_MS` | 10 | How long the worker waits for a batch to fill. |
| `SIGLIP_MAX_QUEUE` | 4096 | Maximum queued images. A request that does not fit gets `503` with `Retry-After`. |
| `SIGLIP_MAX_IMAGES_PER_REQUEST` | 256 | Maximum images in one request. |
