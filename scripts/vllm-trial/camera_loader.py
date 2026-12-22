"""Pipe generated, masked camera clips to the pinned CPU vLLM loader. No model needed."""

import argparse
import base64
import json
import sys

ACTION = 356  # one source frame, between samples of the full 30-second clip


def generate():
    from haven_camera.video_benchmark import numbered
    from selene_agent.services.scene_media import select

    cases = {}
    for seconds in (4, 16, 30):
        data, duration = numbered(seconds, {ACTION: 255})
        cases[f"source-{seconds}"] = base64.b64encode(data).decode("ascii")
    for seconds in (4, 16):
        result = select(data, duration, ACTION * 1000 // 30, "action", seconds)
        expected = [(ACTION + i * 15) * 1000 // 30 for i in range(-seconds, seconds)]
        assert result["offsets"] == expected
        cases[f"window-{seconds}"] = result["media"][0]
    at = ACTION * 1000 // 30
    cases["instant"] = select(data, duration, at, "instant")["media"][0]
    change = select(data, duration, at + 500, "change")
    assert change["offsets"] == [at, at + 1000]
    cases["change"] = change["media"]
    json.dump(cases, sys.stdout)


def check():
    import numpy as np
    from vllm.multimodal.media.image import ImageMediaIO
    from vllm.multimodal.media.video import VideoMediaIO

    cases = json.load(sys.stdin)
    image = ImageMediaIO()
    loader = VideoMediaIO(image, num_frames=32, fps=2)

    def verify(name, frames, expected):
        assert not frames[:, :, :16].any(), "excluded area is visible"
        samples = frames[:, 32, 48].astype(int)
        numbers = (256 * samples[:, 0] + samples[:, 1]).tolist()
        assert numbers == expected, (name, numbers, expected)
        assert (samples[:, 2] == 255).tolist() == [n == ACTION for n in expected]
        print(name, len(numbers), "samples, action present:", ACTION in numbers)

    for seconds in (4, 16, 30):
        name = f"source-{seconds}"
        frames, meta = loader.load_base64("video/mp4", cases[name]).media
        expected = np.linspace(
            0, seconds * 30 - 1, min(32, seconds * 2), dtype=int
        ).tolist()
        assert meta["frames_indices"] == expected and ACTION not in expected, (
            meta,
            expected,
        )
        verify(name, frames, expected)
    for seconds in (4, 16):
        name = f"window-{seconds}"
        frames, meta = loader.load_base64("video/mp4", cases[name]).media
        assert meta["fps"] == 2 and meta["frames_indices"] == list(range(seconds * 2))
        verify(name, frames, [ACTION + i * 15 for i in range(-seconds, seconds)])
    still = image.load_base64("image/png", cases["instant"]).media
    verify("instant", np.asarray(still)[None], [ACTION])
    pair = [image.load_base64("image/png", item).media for item in cases["change"]]
    verify("change", np.stack(pair), [ACTION, ACTION + 30])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("generate", "check"))
    if parser.parse_args().operation == "generate":
        generate()
    else:
        check()
