"""Limits for the images a code policy check may attach."""

import base64
import binascii
import re

MAX_CHECK_FIGURES = 14
MAX_CHECK_FIGURE_BYTES = 512 * 1024
MAX_CHECK_SERIES = 6
MAX_CHECK_SERIES_POINTS = 500
MAX_FIGURES_PER_CHECK = 2

_FIGURE_PATH = re.compile(
    r"^checks/[A-Za-z0-9][A-Za-z0-9._-]{0,63}\.(?:png|jpe?g)$",
    re.IGNORECASE,
)
_PNG = b"\x89PNG\r\n\x1a\n"
_JPEG = b"\xff\xd8\xff"


def valid_check_figure_path(path: str) -> bool:
    """Whether path is one PNG or JPEG file directly under checks/."""
    return bool(_FIGURE_PATH.fullmatch(path))


def check_figure_content_type(path: str) -> str:
    """The content type for a path ``valid_check_figure_path`` accepts."""
    if path.lower().endswith(".png"):
        return "image/png"
    return "image/jpeg"


def check_figure_bytes(path: str, raw: bytes) -> bool:
    """Whether raw is a small PNG or JPEG whose header matches the path."""
    if not raw or len(raw) > MAX_CHECK_FIGURE_BYTES:
        return False
    lower = path.lower()
    if lower.endswith(".png"):
        return raw.startswith(_PNG)
    if lower.endswith((".jpg", ".jpeg")):
        return raw.startswith(_JPEG)
    return False


def decode_check_figure(path: str, encoded: str) -> bytes | None:
    """Decode one figure, or None when the path or the bytes are not an image.

    Args:
        path: A checks/ path from the report.
        encoded: Base64 of the file.

    Returns:
        The image bytes, or None when the path, the encoding, or the header
        is not a figure this job keeps.
    """
    if not isinstance(path, str) or not isinstance(encoded, str):
        return None
    if not valid_check_figure_path(path):
        return None
    try:
        raw = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError):
        return None
    if not check_figure_bytes(path, raw):
        return None
    return raw
