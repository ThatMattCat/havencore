"""Output presets shared by both image APIs and the standalone MCP server."""
from typing import Literal, get_args

AspectRatio = Literal["1:1", "4:3", "3:4", "3:2", "2:3", "16:9", "9:16"]
ToolRatio = Literal[AspectRatio, "square", "landscape", "portrait", "wide", "tall"]
DEFAULT_RATIO: AspectRatio = "1:1"

SIZES: dict[ToolRatio, tuple[int, int]] = {
    "1:1": (1024, 1024),
    "4:3": (1152, 864),
    "3:4": (864, 1152),
    "3:2": (1248, 832),
    "2:3": (832, 1248),
    "16:9": (1536, 864),
    "9:16": (864, 1536),
    # Preserve the original MCP dimensions, including the approximate ratios.
    "square": (1024, 1024),
    "landscape": (1216, 832),
    "portrait": (832, 1216),
    "wide": (1344, 768),
    "tall": (768, 1344),
}

PRESETS = [
    {"ratio": ratio, "width": SIZES[ratio][0], "height": SIZES[ratio][1]}
    for ratio in get_args(AspectRatio)
]
