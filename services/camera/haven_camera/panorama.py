"""Fixed, synthetic RGB sequence and independent pixel extents for detector replay."""

from datetime import datetime, timedelta, timezone

from PIL import Image, ImageDraw

from .domain import Detection
from .video import Header, Sample, Video

WIDTH, HEIGHT = 960, 320
FRAMES = 24
START = datetime(2030, 1, 1, tzinfo=timezone.utc)


def person(draw, x, y, h):
    # 60x160
    def box(*points):
        return [round(a * h / 160) + [x, y][i % 2] for i, a in enumerate(points)]

    def line(color, w, *pts):
        draw.line(
            box(*pts), fill=color, width=max(1, round(w * h / 160)), joint="curve"
        )

    skin = "#c38e70"
    draw.ellipse(box(18, 0, 42, 28), fill="#392322")
    draw.ellipse(box(21, 7, 42, 29), fill=skin)
    line(skin, 11, 30, 21, 30, 39)
    for k in [-1, 1]:
        line("#18181b", 9, 30 + k * 15, 154, 35 + k * 15, 154)
        line("#242a40", 15, 30 + k * 9, 78, 30 + k * 12, 114, 30 + k * 15, 152)
        line(skin, 7, 30 + k * 18, 45, 30 + k * 22, 91)
        line("#8c2426", 11, 30 + k * 13, 39, 30 + k * 20, 59)
    draw.rounded_rectangle(box(12, 32, 48, 83), radius=h / 22, fill="#a03532")


def bike(draw, x, y, h):
    def box(*points):
        return [round(a * h / 100) + [x, y][i % 2] for i, a in enumerate(points)]

    for k in (33, 136):
        draw.ellipse(
            box(k - 32, 36, k + 32, 100), outline="#27262a", width=max(1, h // 23)
        )
        for u, v in [(0, 30), (16, 25), (25, 16), (30, 0), (-16, 25), (-25, 16)]:
            draw.line(box(k + u, 68 + v, k - u, 68 - v), fill="#676569")
    draw.line(
        box(33, 68, 84, 73, 58, 9, 68, 30, 118, 14, 84, 73, 33, 68, 68, 30),
        fill="#a22712",
        width=max(1, h // 23),
    )
    draw.line(box(136, 68, 111, 1, 131, 1), fill="#21272d", width=max(1, h // 23))
    draw.line(box(44, 9, 71, 9), fill="#181819", width=max(1, h // 17))
    draw.ellipse(box(75, 65, 93, 83), fill="#222221")


def cat(draw, x, y, h):
    def box(*points):
        return [round(a * h / 100) + [x, y][i % 2] for i, a in enumerate(points)]

    c = "#332e2b"
    draw.ellipse(box(7, 32, 64, 99), fill=c)
    draw.ellipse(box(14, 5, 56, 45), fill=c)
    for k, t in [(16, 0), (54, -17)]:
        draw.polygon(box(k, 0, k + t, 19, k + t + 17, 19), fill=c)
        draw.ellipse(box(k + t + 1, 19, k + t + 12, 25), fill="#b7b367")
        draw.ellipse(box(k + t + 5, 19, k + t + 8, 25), fill="#101010")
    draw.line(box(40, 90, 70, 95, 89, 77, 80, 67), fill=c, width=max(1, h // 11))


def parcel(draw):
    draw.rectangle((334, 228, 396, 285), fill="#ad7644")
    draw.rectangle((360, 228, 370, 285), fill="#cdaf84")


def scene(index: int, session: object) -> tuple[Video, list[Detection]]:
    """One frame at five samples/s. Boxes use the drawn silhouette before compositing."""
    if not 0 <= index < FRAMES:
        raise ValueError("invalid fixture index")
    image = Image.new("RGB", (WIDTH, HEIGHT), "#b9bec1")
    ground = ImageDraw.Draw(image)
    ground.rectangle((0, 100, WIDTH, 200), fill="#648150")
    ground.rectangle((0, 200, WIDTH, HEIGHT), fill="#87877f")
    truth = []

    def add(label, draw, *args):
        layer = Image.new("RGBA", image.size)
        draw(ImageDraw.Draw(layer), *args)
        left, top, right, bottom = layer.getbbox()
        truth.append(
            Detection(
                label,
                1.0,
                (
                    left / WIDTH,
                    top / HEIGHT,
                    right / WIDTH,
                    bottom / HEIGHT,
                ),
            )
        )
        image.paste(layer, mask=layer)

    if 1 <= index <= 18:
        # Hold still across two periodic boundaries, then add a second person.
        scale = min(index - 1, 3) if index < 15 else 4
        height = 100 + scale * 35
        add("person", person, 455, 290 - height, height)
        height = 60 + scale * 30
        add("vehicle", bike, 40, 260 - height, height)
        height = 60 + scale * 45
        add("animal", cat, 655, 275 - height, height)
        if index >= 16:
            add("person", person, 888 - (index - 16) * 24, 105, 180)
    if 19 <= index <= 22:
        add("package", parcel)
    at = index * 200
    stamp = START + timedelta(milliseconds=at)
    header = Header(
        codec="synthetic",
        pixel_format="rgb24",
        width=WIDTH,
        height=HEIGHT,
        numerator=1,
        denominator=1000,
        pts=at,
        dts=None,
        keyframe=True,
        arrival_ms=at,
        size=WIDTH * HEIGHT * 3,
        parameters_size=0,
    )
    return Video(
        ("panorama", "sub"),
        1,
        index + 1,
        at,
        stamp,
        stamp,
        0,
        session,
        Sample(header, b"", image.tobytes()),
    ), truth
