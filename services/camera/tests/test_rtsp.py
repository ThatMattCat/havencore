"""Opt-in RTSP over interleaved TCP. The only endpoint is a local synthetic peer."""

import asyncio
import os
import re
import struct
import unittest
from fractions import Fraction

from pydantic import SecretStr

from haven_camera.ingest import Limits, Supervisor
from haven_camera.video import Stream

SDP = (
    "v=0\r\no=- 0 0 IN IP4 127.0.0.1\r\ns=synthetic\r\nc=IN IP4 127.0.0.1\r\n"
    "t=0 0\r\nm=video 0 RTP/AVP 96\r\na=rtpmap:96 H264/90000\r\n"
    "a=fmtp:96 packetization-mode=1\r\na=control:trackID=0\r\n"
)


def rtp_units(packet):
    """Keep each interleaved RTP packet within its 16-bit length field."""
    payload = 65535 - 12  # RTP header
    chunk = payload - 2  # FU indicator and header
    units = []
    for nal in re.split(b"\0\0\0?\x01", bytes(packet))[1:]:
        if len(nal) <= payload:
            units.append(nal)
            continue
        # Large Fluent keyframes need H.264 FU-A fragments. Only the
        # final fragment of the last NAL gets the RTP marker in play().
        for offset in range(1, len(nal), chunk):
            header = nal[0] & 31
            if offset == 1:
                header |= 0x80
            if offset + chunk >= len(nal):
                header |= 0x40
            units.append(
                bytes([(nal[0] & 0xE0) | 28, header]) + nal[offset : offset + chunk]
            )
    return units


class PacketTests(unittest.TestCase):
    def test_large_keyframe_preserves_nal_order_and_payload(self):
        data = b"x" * 140000
        small, *parts = rtp_units(b"\0\0\1\x67abc\0\0\0\1\x65" + data)
        self.assertEqual(small, b"\x67abc")
        self.assertEqual(
            [p[:2] for p in parts], [b"\x7c\x85", b"\x7c\x05", b"\x7c\x45"]
        )
        self.assertTrue(all(len(p) + 12 <= 65535 for p in parts))
        self.assertEqual(b"".join(p[2:] for p in parts), data)


def encode(frames, width, height, fps):
    import av

    codec = av.CodecContext.create("libx264", "w")
    codec.width, codec.height = width, height
    codec.pix_fmt = "yuv420p"
    codec.time_base = Fraction(1, fps)
    codec.options = {
        "preset": "ultrafast",
        "tune": "zerolatency",
        "g": str(min(fps, 10)),
    }
    codec.thread_count = 1
    for tick, frame in enumerate(frames):
        frame.pts = tick
        for packet in codec.encode(frame):
            yield rtp_units(packet)


def pictures(width=96):
    import av

    def frames():
        for tick in range(60):
            frame = av.VideoFrame(width, 64, "yuv420p")
            for i, plane in enumerate(frame.planes):
                plane.update(bytes([128 if i else tick * 3 + 32]) * plane.buffer_size)
            yield frame

    return encode(frames(), width, 64, 15)


async def play(reader, writer, frames, *, fps=15, start=None, sdp=SDP, rate=90000):
    try:
        replies = {
            "OPTIONS": "Public: OPTIONS, DESCRIBE, SETUP, PLAY, TEARDOWN\r\n",
            "DESCRIBE": f"Content-Type: application/sdp\r\nContent-Length: {len(sdp)}\r\n",
            "SETUP": "Transport: RTP/AVP/TCP;unicast;interleaved=0-1\r\nSession: 1234\r\n",
            "PLAY": "Session: 1234\r\nRange: npt=0.000-\r\n",
        }
        while True:
            request = (await reader.readuntil(b"\r\n\r\n")).decode()
            method = request.split()[0]
            seq = request.split("CSeq: ")[1].split()[0]
            body = sdp if method == "DESCRIBE" else ""
            reply = f"RTSP/1.0 200 OK\r\nCSeq: {seq}\r\n{replies[method]}\r\n{body}"
            writer.write(reply.encode())
            await writer.drain()
            if method == "PLAY":
                break
        if start:
            await start()
        sequence = 1
        clock = asyncio.get_running_loop().time
        origin = clock()
        for tick, units in enumerate(frames):
            # A test can disconnect the publisher between frames.
            if writer.is_closing():
                return
            for index, nal in enumerate(units):
                marker = 128 if index + 1 == len(units) else 0
                rtp = struct.pack(
                    "!BBHII",
                    128,
                    96 | marker,
                    sequence,
                    9000 + rate * tick // fps,
                    233,
                )
                writer.write(
                    struct.pack("!BBH", 36, 0, len(rtp) + len(nal)) + rtp + nal
                )
                sequence += 1
            await writer.drain()
            await asyncio.sleep(origin + (tick + 1) / fps - clock())
        await reader.read()  # Stall until the watchdog closes this connection.
    except (ConnectionError, asyncio.IncompleteReadError):
        pass
    finally:
        writer.close()


def serve_pair():
    """Two generated roles for the disposable internal test bridge only."""

    async def listen(width, port):
        frames = list(pictures(width)) * 6
        server = await asyncio.start_server(
            lambda r, w: play(r, w, frames), "0.0.0.0", port
        )
        async with server:
            await server.serve_forever()

    async def serve():
        await asyncio.gather(listen(96, 8554), listen(128, 8555))

    asyncio.run(serve())


@unittest.skipUnless(
    os.getenv("HAVEN_CAMERA_TEST_LOOPBACK") == "1", "opt-in synthetic RTSP"
)
class LoopbackTests(unittest.IsolatedAsyncioTestCase):
    async def test_tcp_stall_and_restart(self):
        frames = list(pictures())

        async def connect(reader, writer):
            await play(reader, writer, frames)

        server = await asyncio.start_server(connect, "127.0.0.1", 0)
        async with server:
            port = server.sockets[0].getsockname()[1]
            source = SecretStr(f"rtsp://127.0.0.1:{port}/synthetic")
            streams = [
                Stream(camera="demo", role=role, source=source)
                for role in ("sub", "main")
            ]
            async with Supervisor(streams, Limits(stall_ms=700)) as sup:

                async def pair(epoch):
                    items = {}
                    while len(items) < 2:
                        item = await sup.next()
                        if item.epoch == epoch:
                            items[item.stream] = item
                    return items

                first = await asyncio.wait_for(pair(1), 7)
                fresh = await asyncio.wait_for(pair(2), 10)
                for stream in streams:
                    self.assertFalse(sup.current(first[stream.key]))
                    self.assertTrue(sup.current(fresh[stream.key]))
                    self.assertEqual(sup.buffers[stream.key].counts["stall"], 1)
                self.assertTrue(sup.healthy())
