"""Single-rendition Home Assistant HLS. Never forward a playlist verbatim."""
from collections.abc import Callable
from dataclasses import dataclass
import re

MASTER = "master_playlist.m3u8"
MEDIA = "playlist.m3u8"
PLAYLIST_TYPE = "application/vnd.apple.mpegurl"

# HA can multiplex AAC-LC alongside AVC or HEVC in the same fragments.
_VARIANT = re.compile(
    r'#EXT-X-STREAM-INF:BANDWIDTH=[0-9]{1,12},CODECS="(?:avc[1-4]|hev1|hvc1)'
    r'(?:\.[a-zA-Z0-9.]{1,64})?(?P<aac>,mp4a\.40\.2)?"'
)
_TIMING = re.compile(
    r"#EXT-X-(?:(?:VERSION|TARGETDURATION|MEDIA-SEQUENCE|DISCONTINUITY-SEQUENCE):[0-9]{1,20}"
    r"|INDEPENDENT-SEGMENTS|DISCONTINUITY|PROGRAM-DATE-TIME:[0-9T:Z.+-]{10,40})"
)
_KEY = re.compile(
    r'#EXT-X-KEY:METHOD=AES-128,URI="(?:\./)?((?:key/)?[a-zA-Z0-9_-]{1,80}\.key)"'
    r'(,IV=0x[0-9a-fA-F]{32})?'
)
_SEGMENT = re.compile(r"(?:\./)?(segment/[0-9]{1,20}\.m4s)")


@dataclass(frozen=True)
class Resource:
    path: str
    encrypted: bool = False
    aac: bool = False

    def validate(self, data: bytes):
        # Refuse mislabeled error pages and nested playlists. This checks
        # container signatures only. The player handles decoding.
        if not data or data.startswith(b"#EXTM3U") and not self.path.endswith(".m3u8"):
            raise ValueError()
        if self.path == "init.mp4":
            if (data[4:8] != b"ftyp" or b"moov" not in data or b"vide" not in data
                    or (b"soun" in data) != self.aac or (b"mp4a" in data) != self.aac):
                raise ValueError()
        elif self.path.endswith(".key"):
            if len(data) != 16:
                raise ValueError()
        elif self.path.endswith(".m4s"):
            if self.encrypted:
                if len(data) % 16:
                    raise ValueError()
            elif data[4:8] not in (b"styp", b"moof", b"sidx") or b"mdat" not in data:
                raise ValueError()


def rewrite(path: str, body: bytes, reference: Callable[[Resource], str], *, aac: bool = False) -> str:
    """Rebuild HA's master and complete-segment fMP4 playlist using local IDs."""
    lines = [line for line in body.decode("utf-8").splitlines() if line]
    if not lines or lines[0] != "#EXTM3U" or len(lines) > 512:
        raise ValueError()
    if path == MASTER:
        if len(lines) != 3 or lines[2] != MEDIA or not (variant := _VARIANT.fullmatch(lines[1])):
            raise ValueError()
        media = Resource(MEDIA, aac=bool(variant["aac"]))
        return f"#EXTM3U\n{lines[1]}\n{reference(media)}\n"

    result = ["#EXTM3U"]
    mapped = pending = encrypted = False
    segments = 0
    for line in lines[1:]:
        if pending:
            match = _SEGMENT.fullmatch(line)
            if not match or segments >= 16:
                raise ValueError()
            result.append(reference(Resource(match[1], encrypted)))
            segments += 1
            pending = False
        elif line.startswith(("#EXT-X-PART:", "#EXT-X-PART-INF:", "#EXT-X-PRELOAD-HINT:",
                              "#EXT-X-SERVER-CONTROL:", "#EXT-X-START:")):
            # Offer standard HLS even when HA also advertises low latency
            # parts. Do not expose hints, blocking reloads or partial offsets.
            continue
        elif _TIMING.fullmatch(line):
            result.append(line)
        elif line == '#EXT-X-MAP:URI="init.mp4"' and not encrypted:
            init = Resource("init.mp4", aac=aac)
            result.append(f'#EXT-X-MAP:URI="{reference(init)}"')
            mapped = True
        elif line == "#EXT-X-KEY:METHOD=NONE":
            encrypted = False
            result.append(line)
        elif key := _KEY.fullmatch(line):
            encrypted = True
            local = reference(Resource(key[1]))
            result.append(f'#EXT-X-KEY:METHOD=AES-128,URI="{local}"{key[2] or ""}')
        elif mapped and re.fullmatch(r"#EXTINF:[0-9]{1,5}(?:\.[0-9]{1,9})?,", line):
            result.append(line)
            pending = True
        else:
            raise ValueError()
    if pending or not segments:
        raise ValueError()
    return "\n".join(result) + "\n"
