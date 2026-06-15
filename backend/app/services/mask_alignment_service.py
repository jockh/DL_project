from __future__ import annotations

from typing import Any


def count_mask_pixels(mask: list[list[int]]) -> int:
    return sum(1 for row in mask for value in row if value)


def resize_mask_nearest(
    mask: list[list[int]],
    target_width: int,
    target_height: int,
) -> list[list[int]]:
    """Resize a binary mask using nearest-neighbor sampling."""

    if target_width <= 0 or target_height <= 0:
        return []
    source_height = len(mask)
    source_width = len(mask[0]) if source_height else 0
    if source_width <= 0 or source_height <= 0:
        return [[0 for _ in range(target_width)] for _ in range(target_height)]

    resized: list[list[int]] = []
    for y in range(target_height):
        source_y = min(source_height - 1, int(y * source_height / target_height))
        row: list[int] = []
        for x in range(target_width):
            source_x = min(source_width - 1, int(x * source_width / target_width))
            row.append(1 if mask[source_y][source_x] else 0)
        resized.append(row)
    return resized


def align_crop_mask_to_original(
    *,
    crop_mask: list[list[int]],
    crop: dict[str, Any],
    image_width: int,
    image_height: int,
) -> list[list[int]]:
    """Paste a crop-space mask into an original-image canvas."""

    canvas = [[0 for _ in range(image_width)] for _ in range(image_height)]
    x1 = int(crop.get("source_x1") or (crop.get("padded_bbox") or [0, 0, 0, 0])[0])
    y1 = int(crop.get("source_y1") or (crop.get("padded_bbox") or [0, 0, 0, 0])[1])
    x2 = int(crop.get("source_x2") or (crop.get("padded_bbox") or [0, 0, 0, 0])[2])
    y2 = int(crop.get("source_y2") or (crop.get("padded_bbox") or [0, 0, 0, 0])[3])
    width = max(0, min(image_width, x2) - max(0, x1))
    height = max(0, min(image_height, y2) - max(0, y1))
    if width <= 0 or height <= 0:
        return canvas

    resized = resize_mask_nearest(crop_mask, width, height)
    start_x = max(0, x1)
    start_y = max(0, y1)
    for row_index, row in enumerate(resized):
        dest_y = start_y + row_index
        if dest_y >= image_height:
            break
        for col_index, value in enumerate(row):
            dest_x = start_x + col_index
            if dest_x >= image_width:
                break
            canvas[dest_y][dest_x] = 1 if value else 0
    return canvas


def mask_intersection_count(a: list[list[int]], b: list[list[int]]) -> int:
    height = min(len(a), len(b))
    if height <= 0:
        return 0
    width = min(len(a[0]), len(b[0]))
    return sum(
        1
        for y in range(height)
        for x in range(width)
        if a[y][x] and b[y][x]
    )


def union_masks(masks: list[list[list[int]]], width: int, height: int) -> list[list[int]]:
    union = [[0 for _ in range(width)] for _ in range(height)]
    for mask in masks:
        for y in range(min(height, len(mask))):
            for x in range(min(width, len(mask[y]))):
                if mask[y][x]:
                    union[y][x] = 1
    return union
