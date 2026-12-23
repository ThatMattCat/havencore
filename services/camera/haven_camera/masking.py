"""Conservative polygon coverage for packed RGB24, private to a decoder."""

from math import floor

from .settings import Region


def _spans(points, row):
    """Cover the interior and every edge crossing the pixel row, even thin tips."""
    center = row + 0.5
    crossings = []
    for i, end in enumerate(points):
        (x, y), (u, v) = sorted((points[i - 1], end), key=lambda p: p[1])
        if v < row or y >= row + 1:
            continue
        if v == y:
            yield min(x, u), max(x, u)
            continue
        slope = (u - x) / (v - y)
        left = x + (max(y, row) - y) * slope
        right = x + (min(v, row + 1) - y) * slope
        yield min(left, right), max(left, right)
        if y <= center < v:
            crossings.append(x + (center - y) * slope)
    crossings.sort()
    if len(crossings) % 2:
        raise ValueError("incomplete mask")
    yield from zip(crossings[::2], crossings[1::2])


class Mask:
    """Cache byte ranges for the current geometry only. Never cache pixels."""

    def __init__(self, regions: tuple[Region, ...]):
        self.regions = regions
        self._size = None
        self._spans = []

    def _compile(self, width, height, stride):
        polygons = [
            [(x * width, y * height) for x, y in r.polygon] for r in self.regions
        ]
        for row in range(height):
            spans = (s for points in polygons for s in _spans(points, row))
            end = 0
            for x, u in sorted(spans):
                left = max(end, floor(x))
                right = min(width, floor(u) + 1)
                if left < right:
                    yield row * stride + left * 3, row * stride + right * 3
                    end = right

    def apply(self, data: bytes, width: int, height: int) -> bytes:
        if len(data) != width * height * 3:
            raise ValueError("invalid RGB geometry")
        if not self.regions:
            return data
        result = bytearray(data)
        self.apply_to(result, width, height, width * 3)
        return bytes(result)

    def apply_to(self, plane, width: int, height: int, stride: int) -> None:
        """Mask a private, writable RGB24 plane before reading any crop."""
        if stride < width * 3 or len(plane) < stride * height:
            raise ValueError("invalid RGB stride")
        if not self.regions:
            return
        if self._size != (width, height, stride):
            self._spans = list(self._compile(width, height, stride))
            self._size = width, height, stride
        for start, end in self._spans:
            plane[start:end] = bytes(end - start)
