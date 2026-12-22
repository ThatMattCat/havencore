"""Local analysis of one Matroska or private RTSP input. No audio leaves this process."""

import json
import os
import sys
import time
from contextlib import ExitStack
from pathlib import Path

from pydantic import SecretStr

from .legacy import millis
from .microphone import Window
from .settings import Audio
from .sound_context import MAX_REPORT_LAG_MS
from .video import private_rtsp
from .worker import limit_memory


def run(source, model, audio, origin):
    import av
    import numpy as np

    from .sound import RATE, Analyzer, Yamnet

    config = Audio.model_validate(audio)
    live = origin is None
    if not config.enabled or not config.microphone or not config.classes:
        raise ValueError("unbound microphone")
    if live:
        private_rtsp(SecretStr(source))
    else:
        path = Path(source)
        if (
            path.name != f"{config.microphone}.audio.mkv"
            or not (path.is_file() or path.is_fifo())
            or path.is_symlink()
        ):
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
        with ExitStack() as stack:
            if live:
                container = av.open(
                    source,
                    format="rtsp",
                    options={
                        "rtsp_transport": "tcp",
                        "allowed_media_types": "audio",
                        "protocol_whitelist": "tcp",
                        "fflags": "nobuffer",
                        "analyzeduration": "250000",
                        "probesize": "524288",
                    },
                    timeout=(6, 3),
                )
            else:
                stream = stack.enter_context(path.open("rb"))
                container = av.open(stream, format="matroska", options={"threads": "1"})
            stack.enter_context(container)
            (track,) = container.streams.audio
            track.codec_context.thread_count = 1
            start = None
            elapsed = 0
            for frame in container.decode(track):
                try:
                    if live and start is None and frame.pts is None:
                        continue
                    if (
                        frame.is_corrupt
                        or frame.pts is None
                        or not 8000 <= frame.sample_rate <= 96000
                        or frame.layout.nb_channels > 2
                        or not 0 < frame.samples <= frame.sample_rate
                    ):
                        raise ValueError("invalid microphone frame")
                    timestamp = frame.pts * frame.time_base
                    if start is None:
                        start = timestamp
                        if live:
                            # RTP time describes order, not capture time. Anchor
                            # sample zero to the first decoded block's arrival.
                            origin = millis() - round(
                                1000 * frame.samples / frame.sample_rate
                            )
                    if abs(float(timestamp - start) - elapsed) > 0.005:
                        raise ValueError("discontinuous microphone")
                    elapsed += frame.samples / frame.sample_rate
                    delay = origin + round(elapsed * 1000) - millis()
                    if live and abs(delay) > MAX_REPORT_LAG_MS:
                        raise ValueError("stale microphone clock")
                    if delay > 0:
                        time.sleep(delay / 1000)
                    consume(frame)
                finally:
                    for plane in frame.planes:
                        np.frombuffer(plane, dtype=np.uint8).fill(0)
            if not live:
                consume(None)
    finally:
        analyzer.stop()
    print("end", flush=True)


if __name__ == "__main__":
    limit_memory()
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    run(**json.load(sys.stdin))
