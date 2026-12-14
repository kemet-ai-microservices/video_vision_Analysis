"""Video helpers for the caption service (ported from video_process/video_caption.py).

Long videos are captioned in fixed-length chunks. Instead of cutting each
chunk to a new file with ffmpeg, frames are sampled straight out of the
original file with decord, so no re-encoding (and no ffmpeg binary) is needed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np
from transformers.video_utils import VideoMetadata


@dataclass
class VideoClip:
    """Decoded frames for one chunk, ready for the MiniCPM processor."""

    frames: np.ndarray  # [num_frames, H, W, 3] RGB uint8
    metadata: VideoMetadata
    start: float
    end: float


def plan_chunks(duration: float, chunk_seconds: float, min_last: float = 3.0):
    """[(start, end), ...] covering the video. A last chunk shorter than
    `min_last` seconds is merged into the previous one."""
    if chunk_seconds <= 0 or duration <= chunk_seconds:
        return [(0.0, duration)]
    n = math.ceil(duration / chunk_seconds)
    chunks = [(i * chunk_seconds, min((i + 1) * chunk_seconds, duration)) for i in range(n)]
    if len(chunks) > 1 and chunks[-1][1] - chunks[-1][0] < min_last:
        last = chunks.pop()
        chunks[-1] = (chunks[-1][0], last[1])
    return chunks


class VideoFile:
    """An open video. Use from one thread at a time (decord is not thread-safe)."""

    def __init__(self, path: str) -> None:
        from decord import VideoReader, cpu

        self.reader = VideoReader(path, ctx=cpu(0))
        self.total_frames = len(self.reader)
        self.fps = float(self.reader.get_avg_fps() or 0.0)
        if self.total_frames == 0 or self.fps <= 0:
            raise ValueError("Could not read any frames / fps from the video")
        self.duration = self.total_frames / self.fps

    def decode(
        self,
        start: float,
        end: float,
        sample_frames: Callable[..., list[int] | np.ndarray],
        max_num_frames: int,
    ) -> VideoClip:
        """Sample frames from [start, end) using the processor's own sampler."""
        first = min(int(round(start * self.fps)), self.total_frames - 1)
        last = min(max(int(round(end * self.fps)), first + 1), self.total_frames)
        count = last - first
        metadata = VideoMetadata(
            total_num_frames=count,
            fps=self.fps,
            duration=count / self.fps,
            video_backend="decord",
        )
        local = np.asarray(
            sample_frames(metadata=metadata, max_num_frames=max_num_frames, stack_frames=1),
            dtype=np.int64,
        )
        local = np.clip(local, 0, count - 1)
        frames = self.reader.get_batch((local + first).tolist()).asnumpy()
        metadata.frames_indices = local
        return VideoClip(frames=frames, metadata=metadata, start=start, end=end)

    def close(self) -> None:
        self.reader = None


def srt_time(t: float) -> str:
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"


def to_srt(segments: list[dict]) -> str:
    return "".join(
        f"{n}\n{srt_time(s['start'])} --> {srt_time(s['end'])}\n{s['caption']}\n\n"
        for n, s in enumerate(segments, 1)
    )
