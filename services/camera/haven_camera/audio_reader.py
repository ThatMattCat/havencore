"""Local Matroska microphone stream. No audio leaves this process."""

import json
import os
import sys
import time
from pathlib import Path

from .legacy import millis
from .microphone import Window
from .settings import Audio
from .worker import limit_memory


def run(source, model, audio, origin):
    import av
    import numpy as np

    from .sound import RATE, Analyzer, Yamnet

    config = Audio.model_validate(audio)
    path = Path(source)
    if (
        not config.enabled
        or not config.microphone
        or path.name != f"{config.microphone}.audio.mkv"
    ):
        raise ValueError("unbound microphone")
    if not (path.is_file() or path.is_fifo()) or path.is_symlink():
        raise ValueError("invalid microphone stream")
    classifier = Yamnet(Path(model))
    if not classifier.healthy():
        raise RuntimeError("classifier unavailable")
    analyzer = Analyzer(config, classifier)
    resampler = av.AudioResampler(format="flt", layout="mono", rate=RATE)

    def consume(frame):
        for mono in resampler.resample(frame):
            samples = np.frombuffer(
                mono.planes[0], dtype=np.float32, count=mono.samples
            )
            for offset, flag, scores in analyzer.feed(samples):
                result = Window(end_ms=origin + offset, flag=flag, scores=scores)
                print(result.model_dump_json(), flush=True)

    try:
        # Force a single local demuxer. Never follow a playlist or open a URL.
        with (
            path.open("rb") as stream,
            av.open(stream, format="matroska", options={"threads": "1"}) as container,
        ):
            (track,) = container.streams.audio
            track.codec_context.thread_count = 1
            start = None
            elapsed = 0
            for frame in container.decode(track):
                if (
                    frame.is_corrupt
                    or frame.pts is None
                    or not 8000 <= frame.sample_rate <= 96000
                    or frame.layout.nb_channels > 2
                    or frame.samples > frame.sample_rate
                ):
                    raise ValueError("invalid microphone frame")
                timestamp = frame.pts * frame.time_base
                if start is None:
                    start = timestamp
                if abs(float(timestamp - start) - elapsed) > 0.005:
                    raise ValueError("discontinuous microphone")
                elapsed += frame.samples / frame.sample_rate
                delay = origin + round(elapsed * 1000) - millis()
                if delay > 0:
                    time.sleep(delay / 1000)
                try:
                    consume(frame)
                finally:
                    for plane in frame.planes:
                        np.frombuffer(plane, dtype=np.uint8).fill(0)
            consume(None)
    finally:
        analyzer.stop()
    print("end", flush=True)


if __name__ == "__main__":
    limit_memory()
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    run(**json.load(sys.stdin))
