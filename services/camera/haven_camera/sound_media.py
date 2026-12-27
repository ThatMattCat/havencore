"""The sound test's media side. PyAV runs here, in child processes only.

The Fluent reader (``decoder``) owns one ``Tap``. It copies the stream's
compressed video and audio packets, and the sound as 16 kHz mono PCM, to a
second pipe. A bounded queue and a thread of its own sit in between, so the
picture never waits for sound: when the listener is slow, sound is dropped.

``python -m haven_camera.sound_media <clip.mp4>`` reads such packets on
stdin and writes one MP4. Video is copied. Audio is copied when it is AAC
and encoded to AAC otherwise.

One message is a JSON line, then ``n`` bytes:

    start  the streams: codec, clock and setup of video and of audio (or null)
    v, a   one compressed packet with its pts, dts and duration in ticks
    p      float32 PCM that starts at ``t`` seconds on the stream's clock
    gap    packets were dropped here
    error  something failed; what still works keeps coming
"""

import json
import os
import queue
import sys
import threading
import time
from fractions import Fraction

RATE = 16_000
MAX_LINE = 65536
MAX_BODY = 8 * 1024 * 1024
QUEUED = 256  # messages a slow listener may fall behind before sound is dropped
BAD_AUDIO = 20  # undecodable audio packets in a row before the analysis gives up
# Sample rates the AAC encoder takes.
AAC_RATES = (96000, 88200, 64000, 48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000)


def pack(head: dict, body: bytes = b"") -> bytes:
    line = json.dumps({**head, "n": len(body)}, separators=(",", ":")).encode()
    return line + b"\n" + body


def unpack(source):
    """The next (head, body) of a binary file, or None at its end."""
    line = source.readline(MAX_LINE)
    if not line:
        return None
    head = json.loads(line)
    size = head.get("n") if isinstance(head, dict) else None
    if type(size) is not int or not 0 <= size <= MAX_BODY:
        raise ValueError("invalid sound message")
    body = source.read(size) if size else b""
    if len(body) != size:
        raise EOFError
    return head, body


def _hex(data) -> str:
    return bytes(data or b"").hex()


class Tap:
    """Lives in the Fluent reader. No call raises, and none waits for the listener."""

    def __init__(self, fd: int):
        self.fd = fd
        self.queue: queue.Queue = queue.Queue(QUEUED)
        self.off = False  # set by a failure here, or by a listener that went away
        self.dropped = 0
        self.resampler = None
        self.bad = 0
        self.thread = threading.Thread(target=self._write, daemon=True)
        self.thread.start()

    def _write(self):
        try:
            while (data := self.queue.get()) is not None:
                view = memoryview(data)
                while view:
                    view = view[os.write(self.fd, view) :]
        except OSError:
            pass
        finally:
            self.off = True
            os.close(self.fd)

    def _send(self, head: dict, body: bytes = b""):
        if self.off:
            return
        try:
            if self.dropped:
                self.queue.put_nowait(pack({"k": "gap", "dropped": self.dropped}))
                self.dropped = 0
            self.queue.put_nowait(pack(head, body))
        except queue.Full:
            self.dropped += 1

    def _fail(self, what: str, error: Exception):
        self._send({"k": "error", "what": f"{what}: {type(error).__name__}"})
        self.off = True

    def open(self, container, video):
        """Describe the streams. Returns the audio stream to read as well, or None."""
        try:
            import av

            heard = next(iter(container.streams.audio), None)
            codec = video.codec_context
            head = {
                "k": "start",
                "wall": time.time(),
                "video": {
                    "codec": codec.name,
                    "num": video.time_base.numerator,
                    "den": video.time_base.denominator,
                    "width": codec.width,
                    "height": codec.height,
                    "extra": _hex(codec.extradata),
                },
                "audio": None,
            }
            if heard is not None:
                codec = heard.codec_context
                codec.thread_count = 1
                head["audio"] = {
                    "codec": codec.name,
                    "num": heard.time_base.numerator,
                    "den": heard.time_base.denominator,
                    "rate": codec.sample_rate,
                    "channels": codec.layout.nb_channels,
                    "extra": _hex(codec.extradata),
                }
                self.resampler = av.AudioResampler(format="flt", layout="mono", rate=RATE)
            self._send(head)
            return heard
        except Exception as error:  # noqa: BLE001 - sound never stops the picture
            self._fail("open", error)
            return None

    def video(self, packet):
        try:
            if self.off or not packet.size or packet.pts is None:
                return
            head = {
                "k": "v",
                "pts": packet.pts,
                "dts": packet.pts if packet.dts is None else packet.dts,
                "dur": packet.duration or 0,
                "key": bool(packet.is_keyframe),
                "wall": time.time(),
            }
            self._send(head, bytes(packet))
        except Exception as error:  # noqa: BLE001
            self._fail("video", error)

    def audio(self, packet):
        try:
            if self.off or not packet.size or packet.pts is None or packet.is_corrupt:
                return
            now = time.time()
            head = {
                "k": "a",
                "pts": packet.pts,
                "dts": packet.pts if packet.dts is None else packet.dts,
                "dur": packet.duration or 0,
                "wall": now,
            }
            self._send(head, bytes(packet))
            if self.resampler is not None:
                self._pcm(packet, now)
        except Exception as error:  # noqa: BLE001
            self._fail("audio", error)

    def _pcm(self, packet, now):
        """Decode one packet for the analysis. The packet itself is already sent."""
        try:
            for frame in packet.decode():
                at = packet.pts * packet.time_base if frame.pts is None else frame.pts * frame.time_base
                at = float(at)
                for mono in self.resampler.resample(frame):
                    size = mono.samples * 4
                    self._send({"k": "p", "t": at, "wall": now}, bytes(memoryview(mono.planes[0])[:size]))
                    at += mono.samples / RATE
            self.bad = 0
        except Exception as error:  # noqa: BLE001 - one bad packet is not the end
            self.bad += 1
            if self.bad in (1, BAD_AUDIO):
                self._send({"k": "error", "what": f"decode: {type(error).__name__}"})
            if self.bad >= BAD_AUDIO:
                self.resampler = None

    def close(self):
        """Let the thread send what is queued. Only a stream that ends gets here."""
        try:
            self.queue.put(None, timeout=1)
            self.thread.join(2)
        except Exception:  # noqa: BLE001
            pass


def _adts() -> bytes:
    """One empty AAC frame header: all the AAC demuxer needs to make a stream."""
    head = (0xFFF << 44) | (1 << 40) | (1 << 38) | (8 << 34) | (1 << 30) | (8 << 13) | (0x7FF << 2)
    return head.to_bytes(7, "big") + b"\0"


def write(source, path: str) -> dict:
    """One MP4 from a start message and the packets after it, in arrival order.

    The clip begins at the first video packet, which must be a key frame.
    Sound from before it is left out, so both tracks share one clock.
    """
    import io
    from itertools import chain

    import av

    head, _ = unpack(source)
    video, audio = head["video"], head.get("audio")
    if head.get("k") != "start" or video["codec"] not in ("h264", "hevc"):
        raise ValueError("expected H.264 or HEVC video")
    rest = iter(lambda: unpack(source), None)
    opening = next((m for m in rest if m[0]["k"] == "v"), None)
    if opening is None:
        raise ValueError("no video")
    if not opening[0]["key"]:
        raise ValueError("the clip must begin with a key frame")
    tick = Fraction(video["num"], video["den"])
    copied = bool(audio) and audio["codec"] == "aac" and bool(audio["extra"])
    counts = {"v": 0, "a": 0}
    with (
        av.open(io.BytesIO(), format=video["codec"]) as picture,
        av.open(io.BytesIO(_adts()), format="aac") as sound,
        av.open(path, "w", format="mp4", options={"movflags": "faststart"}) as output,
    ):
        # PyAV needs a stream to copy packets without an encoder. The empty
        # elementary streams supply only the codec type, as in ``remux``.
        dest = output.add_stream_from_template(picture.streams.video[0], opaque=True)
        dest.time_base = tick
        codec = dest.codec_context
        if video["extra"]:
            codec.extradata = bytes.fromhex(video["extra"])
        if video["codec"] == "hevc":
            codec.codec_tag = "hvc1"
        if video["width"] and video["height"]:
            codec.width, codec.height = video["width"], video["height"]
        else:
            # The reader did not know the size: read it from the key frame, as ``remux`` does.
            codec.thread_count = 1
            codec.open()
            codec.parse(opening[1])
            codec.parse(None)
            if not codec.width * codec.height:
                raise ValueError("unknown picture size")
        heard = decoder = resampler = None
        if copied:
            heard = output.add_stream_from_template(sound.streams.audio[0], opaque=True)
            heard.time_base = Fraction(audio["num"], audio["den"])
            heard.codec_context.sample_rate = audio["rate"]
            heard.codec_context.layout = "stereo" if audio["channels"] == 2 else "mono"
            heard.codec_context.extradata = bytes.fromhex(audio["extra"])
        elif audio:
            # Not a codec a browser plays from an MP4: decode it and encode AAC.
            decoder = av.CodecContext.create(audio["codec"], "r")
            decoder.sample_rate = audio["rate"]
            decoder.layout = "stereo" if audio["channels"] == 2 else "mono"
            if audio["extra"]:
                decoder.extradata = bytes.fromhex(audio["extra"])
            decoder.thread_count = 1
            rate = audio["rate"] if audio["rate"] in AAC_RATES else RATE
            heard = output.add_stream("aac", rate=rate)
            heard.codec_context.layout = "mono"
            heard.codec_context.thread_count = 1
            resampler = av.AudioResampler(format="fltp", layout="mono", rate=rate, frame_size=1024)
        first = shift = start = None
        played = 0  # samples of encoded audio so far
        # Some cameras stamp two packets with one time. Each track's decode
        # times must still rise, so the second goes one tick later.
        last = {"v": -1, "a": -1}

        def encoded(frames):
            nonlocal played
            for frame in frames:
                frame.pts, frame.time_base = start + played, Fraction(1, rate)
                played += frame.samples
                for packet in heard.encode(frame):
                    output.mux(packet)
                    counts["a"] += 1

        for h, data in chain([opening], rest):
            if h["k"] == "v":
                if first is None:
                    first = h["dts"]
                    if audio:
                        # The same moment on the audio track's clock.
                        shift = first * tick / Fraction(audio["num"], audio["den"])
                packet = av.Packet(data)
                packet.stream, packet.time_base = dest, tick
                packet.dts = last["v"] = max(h["dts"] - first, last["v"] + 1)
                packet.pts = max(h["pts"] - first, packet.dts)
                packet.duration = h["dur"]
                packet.is_keyframe = h["key"]
                output.mux(packet)
                counts["v"] += 1
            elif h["k"] == "a" and heard is not None and first is not None:
                at = h["pts"] - shift
                if at < 0:
                    continue
                if copied:
                    packet = av.Packet(data)
                    packet.stream, packet.time_base = heard, heard.time_base
                    packet.pts = packet.dts = last["a"] = max(round(at), last["a"] + 1)
                    packet.duration = h["dur"]
                    output.mux(packet)
                    counts["a"] += 1
                    continue
                if start is None:
                    start = round(at * Fraction(audio["num"], audio["den"]) * rate)
                for frame in decoder.decode(av.Packet(data)):
                    encoded(resampler.resample(frame))
        if decoder is not None and start is not None:
            encoded(resampler.resample(None))
            for packet in heard.encode(None):
                output.mux(packet)
                counts["a"] += 1
    return {
        "video_packets": counts["v"],
        "audio_packets": counts["a"],
        "audio": None if not audio else "copied" if copied else "encoded",
        "bytes": os.stat(path).st_size,
    }


if __name__ == "__main__":
    from .worker import limit_memory

    limit_memory()
    print(json.dumps(write(sys.stdin.buffer, sys.argv[1])), flush=True)
