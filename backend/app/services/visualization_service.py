from pathlib import Path
from typing import Any
from PIL import Image, ImageDraw, ImageFont

from app.utils.paths import (
    resolve_project_path,
    to_project_relative_path,
    safe_project_dir_path,
)


class VisualizationService:
    """
    VisualizationService

    Responsibility:
    - Read original uploaded image.
    - Read user-facing food_result.items.
    - Draw bounding boxes and labels.
    - Save visualization image to data/outputs/visualizations/{job_id}.jpg.

    This service is for debugging and frontend preview.
    It should use food_result.items, not raw all_detections.
    """

    def __init__(
        self,
        output_dir: str = "data/outputs/visualizations",
        image_quality: int = 92,
    ):
        self.output_dir = safe_project_dir_path(
            output_dir,
            description="Visualization output directory",
            create=True,
        )

        self.image_quality = image_quality

    def create_job_visualization(
        self,
        *,
        job_id: str,
        image_record: dict[str, Any],
        food_result: dict[str, Any],
    ) -> dict[str, Any]:
        """
        Create visualization image for one inference job.

        Args:
            job_id:
                Inference job ID.

            image_record:
                Image record from images table.
                Must contain storage_path.

            food_result:
                Compact user-facing food result from food_results table.
                Must contain items.

        Returns:
            {
                "job_id": "...",
                "visualization_path": "data/outputs/visualizations/xxx.jpg",
                "num_items_drawn": 4
            }
        """

        image_path = resolve_project_path(image_record["storage_path"])

        if not image_path.exists():
            raise FileNotFoundError(f"Original image not found: {image_path}")

        items = food_result.get("items") or []

        image = Image.open(image_path).convert("RGB")
        draw = ImageDraw.Draw(image)

        font = self._load_font(size=22)
        small_font = self._load_font(size=18)

        num_items_drawn = 0

        for item in items:
            bbox = item.get("bbox") or {}

            x1 = bbox.get("x1")
            y1 = bbox.get("y1")
            x2 = bbox.get("x2")
            y2 = bbox.get("y2")

            if None in (x1, y1, x2, y2):
                continue

            label = self._build_label(item)
            decision_status = item.get("decision_status", "unknown")

            box_color = self._get_color_by_status(decision_status)

            self._draw_box(
                draw=draw,
                bbox=(x1, y1, x2, y2),
                label=label,
                box_color=box_color,
                font=font,
                small_font=small_font,
            )

            num_items_drawn += 1

        output_path = self.output_dir / f"{job_id}.jpg"

        image.save(
            output_path,
            format="JPEG",
            quality=self.image_quality,
            optimize=True,
        )

        return {
            "job_id": job_id,
            "visualization_path": to_project_relative_path(output_path),
            "num_items_drawn": num_items_drawn,
            "image_width": image.width,
            "image_height": image.height,
        }

    def _build_label(
        self,
        item: dict[str, Any],
    ) -> str:
        """
        Build display label for bbox.

        Examples:
        - pizza 0.85
        - Unknown maybe sauce 0.72
        - Uncertain maybe foie_gras 0.81
        """

        display_name = item.get("display_name") or item.get("food_name") or "Unknown"
        confidence = item.get("confidence")

        display_name = str(display_name)

        # Make label shorter for drawing.
        display_name = display_name.replace("Unknown (maybe ", "Unknown maybe ")
        display_name = display_name.replace("Uncertain (maybe ", "Uncertain maybe ")
        display_name = display_name.replace(")", "")

        if isinstance(confidence, (float, int)):
            return f"{display_name} {confidence:.2f}"

        return display_name

    def _get_color_by_status(
        self,
        decision_status: str,
    ) -> tuple[int, int, int]:
        """
        Return RGB color by decision status.

        classified     -> green
        unknown        -> orange
        controversial  -> red
        others         -> blue
        """

        if decision_status == "classified":
            return (30, 180, 90)

        if decision_status == "unknown":
            return (255, 165, 0)

        if decision_status == "controversial":
            return (230, 60, 60)

        return (80, 150, 255)

    def _draw_box(
        self,
        *,
        draw: ImageDraw.ImageDraw,
        bbox: tuple[float, float, float, float],
        label: str,
        box_color: tuple[int, int, int],
        font: ImageFont.ImageFont,
        small_font: ImageFont.ImageFont,
    ):
        """
        Draw one bounding box and label.
        """

        x1, y1, x2, y2 = bbox

        x1 = int(round(x1))
        y1 = int(round(y1))
        x2 = int(round(x2))
        y2 = int(round(y2))

        # Draw bbox with thicker border.
        line_width = 4
        for offset in range(line_width):
            draw.rectangle(
                [x1 - offset, y1 - offset, x2 + offset, y2 + offset],
                outline=box_color,
            )

        # Calculate label background size.
        label_padding_x = 8
        label_padding_y = 5

        try:
            text_bbox = draw.textbbox((0, 0), label, font=font)
            text_width = text_bbox[2] - text_bbox[0]
            text_height = text_bbox[3] - text_bbox[1]
        except Exception:
            text_width = len(label) * 10
            text_height = 24

        label_bg_x1 = x1
        label_bg_y1 = max(0, y1 - text_height - label_padding_y * 2 - 4)
        label_bg_x2 = x1 + text_width + label_padding_x * 2
        label_bg_y2 = label_bg_y1 + text_height + label_padding_y * 2

        # If label would exceed image left/right too much, clamp roughly.
        label_bg_x1 = max(0, label_bg_x1)
        label_bg_y1 = max(0, label_bg_y1)

        draw.rectangle(
            [label_bg_x1, label_bg_y1, label_bg_x2, label_bg_y2],
            fill=box_color,
        )

        draw.text(
            (
                label_bg_x1 + label_padding_x,
                label_bg_y1 + label_padding_y,
            ),
            label,
            fill=(255, 255, 255),
            font=font,
        )

    def _load_font(
        self,
        size: int,
    ) -> ImageFont.ImageFont:
        """
        Load font safely.

        Windows usually has Arial.
        If not available, fallback to PIL default font.
        """

        candidate_fonts = [
            "C:/Windows/Fonts/arial.ttf",
            "C:/Windows/Fonts/msjh.ttc",
            "C:/Windows/Fonts/calibri.ttf",
        ]

        for font_path in candidate_fonts:
            path = Path(font_path)

            if path.exists():
                try:
                    return ImageFont.truetype(str(path), size=size)
                except Exception:
                    continue

        return ImageFont.load_default()