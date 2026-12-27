"""add autoCollapse to Chainlit steps

Revision ID: 68f325e4b96e
Revises: 2029c08d2a18
Create Date: 2026-12-27 20:36:13.049580

"""

from collections.abc import Sequence

from alembic import op
from app.core.config import settings

# revision identifiers, used by Alembic.
revision: str = "68f325e4b96e"
down_revision: str | Sequence[str] | None = "2029c08d2a18"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    cl_schema = settings.chainlit_schema
    op.execute(
        f'ALTER TABLE {cl_schema}.steps ADD COLUMN IF NOT EXISTS "autoCollapse" BOOLEAN;'
    )


def downgrade() -> None:
    cl_schema = settings.chainlit_schema
    op.execute(f'ALTER TABLE {cl_schema}.steps DROP COLUMN IF EXISTS "autoCollapse";')
