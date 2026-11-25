"""Deterministic image transforms for the 58-cell SSCD matrix."""

import hashlib
import io
import math
import random

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps

VERSION = "matrix-v1"
SEED = 720401
LONG_EDGE = 1024
FILL = (245, 246, 249)
JPEG = (75, 40, 15)
SIZE = (256, 128, 64)
CROP = (80, 50, 25)
ANGLES = (5, 15, 30)
MASK = (5, 15, 30)
FRAME = (85, 60, 35)
FLIPS = ("horizontal", "vertical", "both")
COLORS = ("brightness15", "contrast30", "saturation20")
BLUR = (0.8, 2, 4)
STRETCH = (0.8, 1.25, 1.6)


def cells():
    result = [("control", ())]
    for name, values in (
        ("jpeg", JPEG),
        ("resolution", SIZE),
        ("crop", CROP),
        ("flip", FLIPS),
        ("rotate", ANGLES),
        ("color", COLORS),
        ("blur", BLUR),
        ("text", MASK),
        ("frame", FRAME),
        ("stretch", STRETCH),
    ):
        result.extend((name, (value,)) for value in values)
    for name, first, second in (
        ("crop_jpeg", CROP, JPEG),
        ("rotate_text", ANGLES, MASK),
        ("frame_resolution", FRAME, SIZE),
    ):
        result.extend((name, (a, b)) for a in first for b in second)
    assert len(result) == 58
    return result


CELLS = cells()


def rng_for(digest, label):
    seed = hashlib.sha256(f"{VERSION}:{SEED}:{digest}:{label}".encode()).digest()
    return random.Random(seed)


def resize_long(
    image, length, *, allow_upscale=True, resample=Image.Resampling.LANCZOS
):
    if not allow_upscale and max(image.size) <= length:
        return image
    w, h = image.size
    scale = length / max(w, h)
    return image.resize((max(1, round(w * scale)), max(1, round(h * scale))), resample)


def reencode(image, quality):
    with io.BytesIO() as buffer:
        image.save(buffer, "JPEG", quality=quality)
        buffer.seek(0)
        with Image.open(buffer) as encoded:
            return encoded.convert("RGB")


def low_resolution(image, length):
    small = resize_long(image, length, allow_upscale=False)
    return resize_long(small, 512, resample=Image.Resampling.BICUBIC)


def crop_box(image, percent, rng):
    w, h = image.size
    ratio = math.sqrt(percent / 100)
    cw, ch = max(1, round(w * ratio)), max(1, round(h * ratio))
    left, top = rng.randrange(w - cw + 1), rng.randrange(h - ch + 1)
    return left, top, left + cw, top + ch


def rotate(image, angle):
    return image.rotate(angle, Image.Resampling.BILINEAR, expand=True, fillcolor=FILL)


def text_overlay(image, percent, variant):
    result = image.copy()
    w, h = result.size
    layer = ImageDraw.Draw(result)
    if variant == "corner":
        a = max(1, min(w, round(w * math.sqrt(percent / 100))))
        b = max(1, min(h, round(h * math.sqrt(percent / 100))))
        x, y = w - a, 0
    else:
        a, b = w, max(1, min(h, round(h * percent / 100)))
        x, y = 0, h - b
    layer.rectangle((x, y, x + a - 1, y + b - 1), fill=(40, 44, 51))
    layer.text(
        (min(w - 1, x + 4), min(h - 1, y + 3)), "Image credit", fill=(245, 245, 248)
    )
    return result, [x, y, x + a, y + b]


def frame(image, percent):
    w, h = image.size
    factor = math.sqrt(100 / percent)
    cw, ch = max(w + 2, round(w * factor)), max(h + 2, round(h * factor))
    x, y = (cw - w) // 2, max(1, (ch - h) * 2 // 3)
    panel = Image.new("RGB", (cw, ch), FILL)
    draw = ImageDraw.Draw(panel)
    draw.rectangle((0, 0, cw - 1, max(0, y // 2)), fill=(68, 76, 91))
    panel.paste(image, (x, y))
    return panel, [x, y, x + w, y + h]


def variants(original, digest):
    base = resize_long(original, LONG_EDGE, allow_upscale=False)
    # Use exactly the same random crop for a given source and crop level
    # in the single-factor cell and all three corresponding JPEG cells.
    boxes = {p: crop_box(base, p, rng_for(digest, f"crop:{p}")) for p in CROP}
    crops = {p: base.crop(box) for p, box in boxes.items()}
    signed = {a: a * rng_for(digest, f"rotate:{a}").choice((-1, 1)) for a in ANGLES}
    rotated = {a: rotate(base, angle) for a, angle in signed.items()}
    placement = {
        p: rng_for(digest, f"text:{p}").choice(("corner", "subtitle")) for p in MASK
    }
    signs = {k: rng_for(digest, k).choice((-1, 1)) for k in COLORS}
    lowres = {n: low_resolution(base, n) for n in SIZE}
    geometry = {
        "source_size": original.size,
        "work_size": base.size,
        "crop_boxes": boxes,
        "signed_angles": signed,
        "overlay_placement": placement,
        "color_signs": signs,
    }
    yield geometry
    for family, args in CELLS:
        if family == "control":
            image = original
        elif family == "jpeg":
            image = reencode(base, args[0])
        elif family == "resolution":
            image = lowres[args[0]]
        elif family == "crop":
            image = crops[args[0]]
        elif family == "flip":
            image = base
            if args[0] != "vertical":
                image = ImageOps.mirror(image)
            if args[0] != "horizontal":
                image = ImageOps.flip(image)
        elif family == "rotate":
            image = rotated[args[0]]
        elif family == "color":
            (color,) = args
            if color == "brightness15":
                image = ImageEnhance.Brightness(base).enhance(1 + 0.15 * signs[color])
            elif color == "contrast30":
                image = ImageEnhance.Contrast(base).enhance(1 + 0.30 * signs[color])
            else:
                image = ImageEnhance.Color(base).enhance(0.20)
        elif family == "blur":
            image = resize_long(base, 512).filter(ImageFilter.GaussianBlur(args[0]))
        elif family == "text":
            image, _ = text_overlay(base, args[0], placement[args[0]])
        elif family == "frame":
            image, _ = frame(base, args[0])
        elif family == "stretch":
            w, h = base.size
            image = base.resize(
                (max(1, round(w * args[0])), h), Image.Resampling.BICUBIC
            )
        elif family == "crop_jpeg":
            image = reencode(crops[args[0]], args[1])
        elif family == "rotate_text":
            image, _ = text_overlay(rotated[args[0]], args[1], placement[args[1]])
        elif family == "frame_resolution":
            image, _ = frame(lowres[args[1]], args[0])
        else:
            raise AssertionError(family)
        yield image
