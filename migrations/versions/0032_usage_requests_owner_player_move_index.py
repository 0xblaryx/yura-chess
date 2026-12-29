"""Add covering owner/player_move index for bounded returning-player queries.

Revision ID: 0032
Revises: 0031
Create Date: 2026-12-30
"""

from __future__ import annotations

from collections.abc import Sequence

from alembic import op

revision: str = "0032"
down_revision: str | None = "0031"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_index(
        "ix_usage_requests_owner_player_move",
        "usage_requests",
        ["owner_key", "player_move_at", "session_key"],
    )


def downgrade() -> None:
    op.drop_index("ix_usage_requests_owner_player_move", table_name="usage_requests")
