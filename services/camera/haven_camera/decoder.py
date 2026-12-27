"""One disposable PyAV process. Only the private parent pipe carries media."""

import json
import sys
import time
from pathlib import Path

from .masking import Mask
from .settings import Region
from .video import MAX_PAYLOAD, MAX_PIXELS, Header
from .worker import limit_memory


def _rgb(frame, limit=MAX_PAYLOAD) -> bytes:
    # PyAV planes can have padded rows. Never transfer the padding.
    row = frame.width * 3
    if row * frame.height > limit:
        raise ValueError("oversized image")
    plane = frame.reformat(format="rgb24").planes[0]
    pixels = memoryview(plane)
    stride = plane.line_size
    if stride == row:
        return bytes(pixels[: row * frame.height])
    return b"".join(pixels[i * stride : i * stride + row] for i in range(frame.height))


def _leading_dts(packets):
    """Matroska may omit the first few DTS values on a reordered stream."""
    leading = []
    for packet in packets:
        if packet.dts is not None:
            order = packet.dts
            for previous in reversed(leading):
                order -= previous.duration
                previous.dts = order
            yield from leading
            leading.clear()
            yield packet
            yield from packets
            return
        if not packet.size or not packet.duration:
            break
        leading.append(packet)
        if len(leading) > 16 or sum(p.size for p in leading) > MAX_PAYLOAD:
            raise ValueError("missing decode timestamps")
    raise ValueError("incomplete decode clock")


def _rtsp(sound: bool = False) -> dict:
    """How a camera's stream is opened. The sound test adds the audio track, nothing else."""
    return {
        "rtsp_transport": "tcp",
        "allowed_media_types": "video+audio" if sound else "video",
        "protocol_whitelist": "tcp",
        "fflags": "nobuffer",
        "analyzeduration": "250000",
        "probesize": "524288",
    }


def _tap(fd: int | None):
    """The sound test's copy of this stream (see ``sound_media``), when it is on."""
    if fd is None:
        return None
    try:
        from .sound_media import Tap

        return Tap(fd)
    except Exception:  # noqa: BLE001 - sound never stops the picture
        return None


def _run(
    source: str,
    role: str,
    origin_ms: int | None,
    masks: list,
    keyframes: bool = False,
    sound_fd: int | None = None,
) -> None:
    import av

    mask = Mask(tuple(Region.model_validate(m) for m in masks))
    pixels = MAX_PAYLOAD // 3 if role == "sub" else MAX_PIXELS
    options = {"threads": "1", "max_pixels": str(pixels)}
    tap = _tap(sound_fd)
    if origin_ms is None:
        options.update(_rtsp(tap is not None))
        container = av.open(source, format="rtsp", options=options, timeout=(6, 3))
    else:
        # Force the demuxer. A fixture cannot turn into a playlist or URL.
        fmt = {".ts": "mpegts", ".mkv": "matroska"}[Path(source).suffix]
        options["protocol_whitelist"] = "file"
        container = av.open(str(Path(source).resolve()), format=fmt, options=options)
    with container:
        stream = container.streams.video[0]
        codec = stream.codec_context
        codec.thread_count = 1
        # Demuxer dimensions can stay fixed during an in-band format change.
        # Preserve the actual sequence headers without decoding the main stream.
        parameters = codec.extradata or b""
        extract = None
        if role == "main" and (
            codec.name == "mpeg2video"
            or (codec.name in {"h264", "hevc"} and not parameters.startswith(b"\x01"))
        ):
            extract = av.bitstream.BitStreamFilterContext("extract_extradata", stream)
        base = None
        started = False
        output = sys.stdout.buffer
        heard = tap.open(container, stream) if tap is not None else None
        packets = container.demux(stream) if heard is None else container.demux(stream, heard)
        if origin_ms is not None and role == "main" and codec.has_b_frames:
            packets = _leading_dts(packets)
        for packet in packets:
            if heard is not None and packet.stream_index == heard.index:
                tap.audio(packet)
                continue
            if packet.is_corrupt:
                raise ValueError("corrupt video")
            if role == "main" and not packet.size:
                continue  # PyAV's decoder flush sentinel
            if tap is not None:
                tap.video(packet)
            if keyframes and role == "sub" and not packet.is_keyframe:
                continue  # the live picture only needs key frames
            if extract is not None:
                (packet,) = extract.filter(packet)
            side = packet.get_sidedata("new_extradata")
            if side:
                parameters = bytes(side)
            for unit in packet.decode() if role == "sub" else (packet,):
                # Some RTSP sessions start with an untimed access unit.
                # Decode through it, but never assign it a made-up timestamp.
                if unit.pts is None and not started:
                    continue
                if unit.is_corrupt or unit.pts is None:
                    raise ValueError("invalid video timestamp or payload")
                started = True
                dts = unit.dts if role == "main" else None
                tick = unit.time_base
                arrival = time.monotonic_ns() // 1_000_000
                presentation = None
                timestamp = unit.pts * tick
                if origin_ms is not None:
                    # A reopened fixture continues on the same playback clock.
                    order = unit.pts if dts is None else dts
                    if base is None:
                        base = order * tick
                        first_pts = unit.pts * tick
                    timestamp -= first_pts
                    presentation = origin_ms + int(timestamp * 1000)
                    due = origin_ms + int((order * tick - base) * 1000)
                    if due > arrival:
                        time.sleep((due - arrival) / 1000)
                    arrival = due
                if role == "sub":
                    width, height = unit.width, unit.height
                    pixel_format = unit.format.name
                    data = mask.apply(_rgb(unit), width, height)
                else:
                    width, height = codec.width, codec.height
                    pixel_format = codec.pix_fmt or ""
                    if unit.size > MAX_PAYLOAD:
                        raise ValueError("oversized packet")
                    data = bytes(unit)
                header = Header(
                    codec=codec.name,
                    pixel_format=pixel_format,
                    width=width,
                    height=height,
                    numerator=tick.numerator,
                    denominator=tick.denominator,
                    pts=unit.pts,
                    dts=dts,
                    keyframe=bool(
                        unit.key_frame if role == "sub" else unit.is_keyframe
                    ),
                    arrival_ms=arrival,
                    presentation_ms=presentation,
                    duration_ticks=unit.duration or 0,
                    # Difference of endpoints avoids fictitious gaps at 30 fps.
                    duration_ms=int((timestamp + (unit.duration or 0) * tick) * 1000)
                    - int(timestamp * 1000),
                    size=len(data),
                    parameters_size=len(parameters),
                )
                output.write(header.model_dump_json().encode() + b"\n")
                output.write(parameters)
                output.write(data)
                output.flush()
        if tap is not None:
            tap.close()
        output.write(b"end\n")
        output.flush()


if __name__ == "__main__":
    limit_memory()
    _run(**json.load(sys.stdin))
