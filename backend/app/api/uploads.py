from datetime import datetime
from pathlib import Path
from typing import Any
import uuid
import hashlib
import shutil

from fastapi import (
    APIRouter,
    UploadFile,
    File,
    HTTPException,
    Depends,
)

from PIL import Image, UnidentifiedImageError

from app.database.db import (
    insert_image,
    get_image_by_id,
    get_images_by_user_id,
)

from app.auth.dependencies import get_current_user

from app.utils.paths import (
    resolve_project_path,
    to_project_relative_path,
)


router = APIRouter()


# ============================================================
# Upload Config
# ============================================================

ALLOWED_CONTENT_TYPES = {
    "image/jpeg": ".jpg",
    "image/png": ".png",
    "image/webp": ".webp",
}

MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB

UPLOAD_BASE_DIR = "data/uploads"


# ============================================================
# Helper Functions
# ============================================================

def _get_file_extension(content_type: str) -> str:
    """
    Get safe file extension from content type.
    """

    extension = ALLOWED_CONTENT_TYPES.get(content_type)

    if extension is None:
        raise HTTPException(
            status_code=400,
            detail={
                "error_type": "UnsupportedFileType",
                "stage": "upload",
                "message": "Unsupported image type",
                "content_type": content_type,
                "allowed_content_types": sorted(ALLOWED_CONTENT_TYPES.keys()),
                "hint": "Please upload JPG, PNG, or WEBP image.",
            },
        )

    return extension


def _calculate_sha256(file_path: Path) -> str:
    """
    Calculate SHA256 hash for uploaded file.
    """

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def _get_image_size(file_path: Path) -> tuple[int | None, int | None]:
    """
    Read image width and height.

    Returns:
        (width, height)

    Raises:
        HTTPException if image cannot be opened.
    """

    try:
        with Image.open(file_path) as image:
            return image.width, image.height

    except UnidentifiedImageError:
        raise HTTPException(
            status_code=400,
            detail={
                "error_type": "InvalidImageFile",
                "stage": "upload",
                "message": "Uploaded file is not a valid image",
                "storage_path": to_project_relative_path(file_path),
                "hint": "The file extension or content type may be image-like, but PIL cannot open it.",
            },
        )

    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail={
                "error_type": "ImageReadError",
                "stage": "upload",
                "message": str(e),
                "storage_path": to_project_relative_path(file_path),
                "hint": "The image may be corrupted or unsupported.",
            },
        )


def _safe_filename(filename: str | None) -> str:
    """
    Keep original filename only for display/debug.

    The actual saved filename uses UUID, so this is not used for storage path.
    """

    if not filename:
        return "uploaded_image"

    return Path(filename).name


def _build_upload_dir() -> Path:
    """
    Build date-based upload directory.

    Example:
        data/uploads/2026-05-23/
    """

    today = datetime.now().strftime("%Y-%m-%d")
    upload_dir = resolve_project_path(UPLOAD_BASE_DIR) / today
    upload_dir.mkdir(parents=True, exist_ok=True)

    return upload_dir


def _format_image_response(
    image_record: dict[str, Any],
) -> dict[str, Any]:
    """
    Format image record for API response.
    """

    return {
        "id": image_record.get("id"),
        "user_id": image_record.get("user_id"),

        "original_filename": image_record.get("original_filename"),
        "storage_path": image_record.get("storage_path"),

        "content_type": image_record.get("content_type"),
        "original_content_type": image_record.get("original_content_type"),

        "file_hash": image_record.get("file_hash"),
        "file_size": image_record.get("file_size"),

        "width": image_record.get("width"),
        "height": image_record.get("height"),

        "created_at": image_record.get("created_at"),
    }


# ============================================================
# Routes
# ============================================================

@router.post("/image")
async def upload_image(
    file: UploadFile = File(...),
    current_user: dict = Depends(get_current_user),
):
    """
    Upload image.

    Authentication:
    - Required

    Ownership:
    - images.user_id = current_user["id"]

    Flow:
    1. Validate content type.
    2. Save file to data/uploads/YYYY-MM-DD/{uuid}.ext
    3. Validate image can be opened.
    4. Calculate file hash.
    5. Save metadata to images table.
    6. Return image record.
    """

    if file.content_type is None:
        raise HTTPException(
            status_code=400,
            detail={
                "error_type": "MissingContentType",
                "stage": "upload",
                "message": "Uploaded file has no content type",
                "hint": "Please upload a valid image file.",
            },
        )

    extension = _get_file_extension(file.content_type)

    image_id = str(uuid.uuid4())
    original_filename = _safe_filename(file.filename)

    upload_dir = _build_upload_dir()
    storage_path = upload_dir / f"{image_id}{extension}"

    file_size = 0

    try:
        with open(storage_path, "wb") as buffer:
            while True:
                chunk = await file.read(1024 * 1024)

                if not chunk:
                    break

                file_size += len(chunk)

                if file_size > MAX_FILE_SIZE_BYTES:
                    buffer.close()

                    if storage_path.exists():
                        storage_path.unlink()

                    raise HTTPException(
                        status_code=413,
                        detail={
                            "error_type": "FileTooLarge",
                            "stage": "upload",
                            "message": "Uploaded image is too large",
                            "max_file_size_bytes": MAX_FILE_SIZE_BYTES,
                            "actual_file_size_bytes": file_size,
                            "hint": "Please upload an image smaller than 10 MB.",
                        },
                    )

                buffer.write(chunk)

    except HTTPException:
        raise

    except Exception as e:
        if storage_path.exists():
            storage_path.unlink()

        raise HTTPException(
            status_code=500,
            detail={
                "error_type": type(e).__name__,
                "stage": "upload",
                "message": str(e),
                "hint": "Failed to save uploaded image. Check directory permissions.",
            },
        )

    finally:
        await file.close()

    width, height = _get_image_size(storage_path)
    file_hash = _calculate_sha256(storage_path)

    now = datetime.now().isoformat()

    relative_storage_path = to_project_relative_path(storage_path)

    image_data = {
        "id": image_id,

        # Important:
        # This links uploaded image to current logged-in user.
        "user_id": current_user["id"],

        "original_filename": original_filename,
        "storage_path": relative_storage_path,

        "content_type": file.content_type,
        "original_content_type": file.content_type,

        "file_hash": file_hash,
        "file_size": file_size,
        "width": width,
        "height": height,

        "created_at": now,
    }

    try:
        insert_image(image_data)

    except Exception as e:
        # DB insert failed, remove physical uploaded file to avoid orphan file.
        if storage_path.exists():
            storage_path.unlink()

        raise HTTPException(
            status_code=500,
            detail={
                "error_type": type(e).__name__,
                "stage": "database",
                "message": str(e),
                "hint": "Image file was saved, but database insert failed. File has been removed.",
            },
        )

    image_record = get_image_by_id(image_id)

    if image_record is None:
        raise HTTPException(
            status_code=500,
            detail={
                "error_type": "ImageRecordNotFoundAfterInsert",
                "stage": "database",
                "message": "Image was inserted but could not be retrieved",
                "image_id": image_id,
            },
        )

    return {
        "success": True,
        "message": "Image uploaded successfully",
        "data": {
            "image": _format_image_response(image_record),

            # Backward-compatible fields for older frontend code.
            "id": image_record["id"],
            "image_id": image_record["id"],
            "storage_path": image_record["storage_path"],
        },
        "error": None,
    }


@router.get("/image/{image_id}")
def get_uploaded_image(
    image_id: str,
    current_user: dict = Depends(get_current_user),
):
    """
    Get uploaded image metadata.

    User can only access own images.
    Admin can access all images.
    """

    image_record = get_image_by_id(image_id)

    if image_record is None:
        raise HTTPException(
            status_code=404,
            detail={
                "error_type": "ImageRecordNotFound",
                "stage": "database",
                "message": "Image record not found",
                "image_id": image_id,
            },
        )

    image_owner_id = image_record.get("user_id")
    current_user_id = current_user.get("id")
    current_role = current_user.get("role")

    if current_role != "admin" and image_owner_id != current_user_id:
        raise HTTPException(
            status_code=403,
            detail={
                "error_type": "ImageAccessDenied",
                "stage": "auth",
                "message": "You can only access your own uploaded images",
                "image_id": image_id,
                "owner_user_id": image_owner_id,
                "current_user_id": current_user_id,
            },
        )

    return {
        "success": True,
        "message": "Image retrieved successfully",
        "data": {
            "image": _format_image_response(image_record),
        },
        "error": None,
    }


@router.get("/me/images")
def list_my_uploaded_images(
    limit: int = 100,
    current_user: dict = Depends(get_current_user),
):
    """
    List current user's uploaded images.
    """

    images = get_images_by_user_id(
        current_user["id"],
        limit=limit,
    )

    return {
        "success": True,
        "message": "Uploaded images retrieved successfully",
        "data": {
            "count": len(images),
            "images": [
                _format_image_response(image)
                for image in images
            ],
        },
        "error": None,
    }