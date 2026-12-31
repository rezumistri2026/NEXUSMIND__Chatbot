"""Turns the cream-background JPG logos into transparent PNGs so they blend
with any background (dark or light). No Streamlit imports, so it can be tested alone."""
import base64
import io

import numpy as np
from PIL import Image, ImageFilter


def make_logo_png(path: str, dark: bool, max_width: int = 900, pad: int = 14) -> str:
    """Return a base64 PNG string with the paper background removed."""
    img = Image.open(path).convert("RGB")
    w, h = img.size

    # 1) Estimate the (slightly uneven) background colour per channel.
    scale = 8
    small = img.resize((max(w // scale, 1), max(h // scale, 1)), Image.LANCZOS)
    channels = []
    for ch in small.split():
        ch = ch.filter(ImageFilter.MaxFilter(25)).filter(ImageFilter.GaussianBlur(5))
        channels.append(np.asarray(ch.resize((w, h), Image.BILINEAR), dtype=np.float32))
    bg = np.maximum(np.stack(channels, axis=2), 1.0)

    # 2) Anything darker than the background becomes "ink" (alpha).
    px = np.asarray(img, dtype=np.float32)
    alpha = np.clip(((bg - px) / bg).max(axis=2), 0, 1)
    alpha = np.clip((alpha - 0.03) * 1.4, 0, 1)
    a3 = alpha[..., None]

    # 3) Recover the ink colour (un-blend from the background).
    rgb = np.where(a3 > 0.02, (px - bg * (1 - a3)) / np.maximum(a3, 0.05), px)
    rgb = np.clip(rgb, 0, 255)

    if dark:
        # Lighten ink so grey text and thin lines stay readable on dark backgrounds.
        rgb = rgb * 0.65 + 255 * 0.35
        gated = np.clip((alpha - 0.10) / 0.90, 0, 1)  # drop faint background noise first
        alpha = np.clip(np.power(gated, 0.65) * 1.5, 0, 1)

    out = np.dstack([rgb, alpha * 255]).astype(np.uint8)
    im = Image.fromarray(out, "RGBA")

    # 4) Trim empty margins.
    ys, xs = np.where(alpha > 0.15)
    if len(xs):
        box = (
            max(int(xs.min()) - pad, 0),
            max(int(ys.min()) - pad, 0),
            min(int(xs.max()) + pad, w),
            min(int(ys.max()) + pad, h),
        )
        im = im.crop(box)

    if im.width > max_width:
        im = im.resize((max_width, int(im.height * max_width / im.width)), Image.LANCZOS)

    buf = io.BytesIO()
    im.save(buf, "PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode()
