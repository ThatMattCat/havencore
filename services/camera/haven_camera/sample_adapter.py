"""Example RegionDetector for the painted parcel in panorama/v1. Replay only."""

import asyncio
import math

from PIL import Image, ImageChops

from .domain import Detection, Manifest


class PaintedParcel:
    """Find one patch of the fixture's cardboard color in a masked square."""

    size = 300
    manifest = Manifest(
        adapter_id="fixture",
        interface_version=1,
        classes=("package",),
        input_format="uint8 RGB 300x300",
        configuration_schema="detector/v1",
        required_devices=("cpu",),
    )

    def healthy(self) -> bool:
        return True  # Stateless, no weights or worker to initialize.

    async def detect(
        self, image: Image.Image, deadline: float
    ) -> tuple[Detection, ...]:
        loop = asyncio.get_running_loop()
        if not math.isfinite(deadline) or loop.time() >= deadline:
            raise asyncio.TimeoutError
        if image.mode != "RGB" or image.size != (self.size, self.size):
            raise ValueError("expected a padded RGB square")

        # Yield before the bounded pixel operation. A native model needs
        # its own cancellable executor or supervised worker instead.
        await asyncio.sleep(0)
        ink = Image.new("RGB", image.size, "#ad7644")
        red, green, blue = ImageChops.difference(image, ink).split()
        distance = ImageChops.lighter(red, ImageChops.lighter(green, blue))
        patch = distance.point(lambda value: 255 if value <= 8 else 0)
        bounds = patch.getbbox()
        if loop.time() >= deadline:
            raise asyncio.TimeoutError
        if bounds is None:
            return ()
        left, top, right, bottom = bounds
        box = left / self.size, top / self.size, right / self.size, bottom / self.size
        return (Detection("package", 1.0, box),)
