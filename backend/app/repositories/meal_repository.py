from __future__ import annotations

from datetime import date
from typing import Any
import logging
import sqlite3

from app.database.db import db_session


logger = logging.getLogger(__name__)


class MealRepository:
    """SQLite repository for structured meal history."""

    def get_meal_by_job_id(
        self,
        conn: sqlite3.Connection,
        job_id: str,
    ) -> dict[str, Any] | None:
        """Return one meal by job id inside the current transaction."""

        row = conn.execute(
            "SELECT * FROM meals WHERE job_id = ?",
            (job_id,),
        ).fetchone()
        return dict(row) if row is not None else None

    def next_meal_number(
        self,
        conn: sqlite3.Connection,
        *,
        user_id: str,
        meal_date: str,
    ) -> int:
        """Compute the next meal number for a user and local date."""

        row = conn.execute(
            """
            SELECT COALESCE(MAX(meal_number), 0) AS max_meal_number
            FROM meals
            WHERE user_id = ?
              AND meal_date = ?
            """,
            (user_id, meal_date),
        ).fetchone()
        return int(row["max_meal_number"] or 0) + 1

    def insert_meal(
        self,
        conn: sqlite3.Connection,
        meal: dict[str, Any],
    ) -> None:
        """Insert one meal row."""

        conn.execute(
            """
            INSERT INTO meals (
                id, user_id, job_id, image_id,
                meal_date, meal_number, meal_type, recorded_at,
                total_calories_kcal, total_weight_g, calories_min_kcal, calories_max_kcal,
                total_protein_g, total_fat_g, total_carbohydrate_g,
                meal_summary, nutritional_summary, balance_level,
                positive_aspects_json, main_concerns_json,
                recommendations_json, disclaimer,
                nutrition_status, nutrition_method,
                created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                meal["id"],
                meal["user_id"],
                meal["job_id"],
                meal["image_id"],
                meal["meal_date"],
                meal["meal_number"],
                meal.get("meal_type"),
                meal["recorded_at"],
                meal["total_calories_kcal"],
                meal["total_weight_g"],
                meal["calories_min_kcal"],
                meal["calories_max_kcal"],
                meal["total_protein_g"],
                meal["total_fat_g"],
                meal["total_carbohydrate_g"],
                meal.get("meal_summary"),
                meal.get("nutritional_summary"),
                meal.get("balance_level"),
                meal.get("positive_aspects_json"),
                meal.get("main_concerns_json"),
                meal.get("recommendations_json"),
                meal.get("disclaimer"),
                meal["nutrition_status"],
                meal.get("nutrition_method"),
                meal["created_at"],
                meal.get("updated_at"),
            ),
        )

    def insert_meal_item(
        self,
        conn: sqlite3.Connection,
        item: dict[str, Any],
    ) -> None:
        """Insert one meal item row."""

        conn.execute(
            """
            INSERT INTO meal_items (
                id, meal_id, detection_index,
                food_name, display_name, decision_status, recognition_confidence,
                estimated_area_cm2, area_method, area_status,
                estimated_volume_cm3, volume_min_cm3, volume_max_cm3,
                volume_confidence, volume_status, volume_error_code,
                estimated_weight_g, weight_min_g, weight_max_g,
                preparation,
                calories_kcal, calories_min_kcal, calories_max_kcal,
                protein_g, fat_g, carbohydrate_g,
                nutrition_confidence, assumptions_json,
                include_in_total, exclusion_reason,
                created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                item["id"],
                item["meal_id"],
                item["detection_index"],
                item["food_name"],
                item.get("display_name"),
                item.get("decision_status"),
                item.get("recognition_confidence"),
                item.get("estimated_area_cm2"),
                item.get("area_method"),
                item.get("area_status"),
                item.get("estimated_volume_cm3"),
                item.get("volume_min_cm3"),
                item.get("volume_max_cm3"),
                item.get("volume_confidence"),
                item.get("volume_status"),
                item.get("volume_error_code"),
                item.get("estimated_weight_g"),
                item.get("weight_min_g"),
                item.get("weight_max_g"),
                item.get("preparation"),
                item["calories_kcal"],
                item["calories_min_kcal"],
                item["calories_max_kcal"],
                item["protein_g"],
                item["fat_g"],
                item["carbohydrate_g"],
                item.get("nutrition_confidence"),
                item.get("assumptions_json"),
                1 if item.get("include_in_total", True) else 0,
                item.get("exclusion_reason"),
                item["created_at"],
                item.get("updated_at"),
            ),
        )

    def list_user_meals(
        self,
        *,
        user_id: str,
        date_from: date | None = None,
        date_to: date | None = None,
        meal_type: str | None = None,
        page: int = 1,
        page_size: int = 20,
        sort_order: str = "desc",
    ) -> tuple[list[dict[str, Any]], int]:
        """List current user's succeeded meals with aggregate item data."""

        where = ["m.user_id = ?", "m.nutrition_status = 'succeeded'"]
        params: list[Any] = [user_id]

        if date_from is not None:
            where.append("m.meal_date >= ?")
            params.append(date_from.isoformat())
        if date_to is not None:
            where.append("m.meal_date <= ?")
            params.append(date_to.isoformat())
        if meal_type is not None:
            where.append("m.meal_type = ?")
            params.append(meal_type)

        where_sql = " AND ".join(where)
        order = "ASC" if sort_order == "asc" else "DESC"
        offset = (page - 1) * page_size

        with db_session() as conn:
            count_row = conn.execute(
                f"SELECT COUNT(*) AS count FROM meals m WHERE {where_sql}",
                params,
            ).fetchone()
            total = int(count_row["count"] if count_row is not None else 0)

            rows = conn.execute(
                f"""
                SELECT
                    m.*,
                    COUNT(mi.id) AS food_count,
                    GROUP_CONCAT(COALESCE(mi.display_name, mi.food_name), '||') AS food_names
                FROM meals m
                LEFT JOIN meal_items mi ON mi.meal_id = m.id
                WHERE {where_sql}
                GROUP BY m.id
                ORDER BY m.recorded_at {order}
                LIMIT ?
                OFFSET ?
                """,
                [*params, page_size, offset],
            ).fetchall()

        return [dict(row) for row in rows], total

    def get_user_meal(
        self,
        *,
        user_id: str,
        meal_id: str,
    ) -> dict[str, Any] | None:
        """Get one meal owned by a user."""

        with db_session() as conn:
            row = conn.execute(
                """
                SELECT *
                FROM meals
                WHERE id = ?
                  AND user_id = ?
                """,
                (meal_id, user_id),
            ).fetchone()
            return dict(row) if row is not None else None

    def get_meal_items(self, meal_id: str) -> list[dict[str, Any]]:
        """Get all items for one meal."""

        with db_session() as conn:
            rows = conn.execute(
                """
                SELECT *
                FROM meal_items
                WHERE meal_id = ?
                ORDER BY detection_index ASC
                """,
                (meal_id,),
            ).fetchall()
            return [dict(row) for row in rows]

    def update_user_meal(
        self,
        *,
        user_id: str,
        meal_id: str,
        meal_type: str | None,
        updated_at: str,
    ) -> bool:
        """Update meal_type for a user-owned meal."""

        with db_session() as conn:
            cursor = conn.execute(
                """
                UPDATE meals
                SET meal_type = ?, updated_at = ?
                WHERE id = ?
                  AND user_id = ?
                """,
                (meal_type, updated_at, meal_id, user_id),
            )
            return cursor.rowcount > 0

    def delete_user_meal(
        self,
        *,
        user_id: str,
        meal_id: str,
    ) -> bool:
        """Delete a user-owned meal. meal_items cascade via foreign key."""

        with db_session() as conn:
            cursor = conn.execute(
                """
                DELETE FROM meals
                WHERE id = ?
                  AND user_id = ?
                """,
                (meal_id, user_id),
            )
            return cursor.rowcount > 0

    def calorie_trend_by_meal(
        self,
        *,
        user_id: str,
        date_from: str,
        date_to: str,
    ) -> list[dict[str, Any]]:
        """Return per-meal calorie points in chart order."""

        with db_session() as conn:
            rows = conn.execute(
                """
                SELECT *
                FROM meals
                WHERE user_id = ?
                  AND nutrition_status = 'succeeded'
                  AND meal_date >= ?
                  AND meal_date <= ?
                ORDER BY meal_date ASC, meal_number ASC, recorded_at ASC
                """,
                (user_id, date_from, date_to),
            ).fetchall()
            return [dict(row) for row in rows]

    def calorie_trend_by_day(
        self,
        *,
        user_id: str,
        date_from: str,
        date_to: str,
    ) -> list[dict[str, Any]]:
        """Return daily calorie totals using SQL aggregation."""

        with db_session() as conn:
            rows = conn.execute(
                """
                SELECT
                    meal_date,
                    SUM(total_calories_kcal) AS total_calories_kcal,
                    SUM(total_protein_g) AS total_protein_g,
                    SUM(total_fat_g) AS total_fat_g,
                    SUM(total_carbohydrate_g) AS total_carbohydrate_g,
                    COUNT(*) AS meal_count
                FROM meals
                WHERE user_id = ?
                  AND nutrition_status = 'succeeded'
                  AND meal_date >= ?
                  AND meal_date <= ?
                GROUP BY meal_date
                ORDER BY meal_date ASC
                """,
                (user_id, date_from, date_to),
            ).fetchall()
            return [dict(row) for row in rows]

    def today_summary(
        self,
        *,
        user_id: str,
        meal_date: str,
    ) -> list[dict[str, Any]]:
        """Return all succeeded meals for one local day."""

        with db_session() as conn:
            rows = conn.execute(
                """
                SELECT id, meal_number, meal_type, total_calories_kcal,
                       total_protein_g, total_fat_g, total_carbohydrate_g
                FROM meals
                WHERE user_id = ?
                  AND nutrition_status = 'succeeded'
                  AND meal_date = ?
                ORDER BY meal_number ASC
                """,
                (user_id, meal_date),
            ).fetchall()
            return [dict(row) for row in rows]
