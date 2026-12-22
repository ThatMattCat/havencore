"""A generated 32 kHz stereo alarm fixture. No external inputs."""

import io
import sys

import av
import numpy as np


def generate(path):
    with av.open(path, mode="w", format="matroska") as output:
        stream = output.add_stream("pcm_s16le", rate=32000)
        stream.layout = "stereo"
        for index in range(27):
            t = (np.arange(3200) + index * 3200) / 32000 - 1.44
            tone = (
                (t >= 0) * ((t + 0.09) % 0.7 < 0.35) * 0.4 * np.sin(2 * np.pi * 550 * t)
            )
            stereo = np.repeat((tone * 32768).astype("int16"), 2).reshape(1, -1)
            frame = av.AudioFrame.from_ndarray(stereo, format="s16", layout="stereo")
            frame.sample_rate = 32000
            for packet in stream.encode(frame):
                output.mux(packet)
        for packet in stream.encode(None):
            output.mux(packet)


if __name__ == "__main__":
    with io.BytesIO() as data:
        generate(data)
        sys.stdout.buffer.write(data.getvalue())
