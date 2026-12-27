"""add_langgraph_checkpointer_and_chainlit_schemas

Revision ID: 2029c08d2a18
Revises: fa90b64b2d42
Create Date: 2026-12-27 10:42:01.352745

"""

from collections.abc import Sequence

from alembic import op
from app.core.config import settings

# revision identifiers, used by Alembic.
revision: str = "2029c08d2a18"
down_revision: str | Sequence[str] | None = "fa90b64b2d42"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    langgraph_schema = settings.langgraph_schema
    chainlit_schema = settings.chainlit_schema

    op.execute(f"CREATE SCHEMA IF NOT EXISTS {langgraph_schema};")
    op.execute(f"CREATE SCHEMA IF NOT EXISTS {chainlit_schema};")

    op.execute(f"""
        CREATE TABLE IF NOT EXISTS {chainlit_schema}.users (
            "id" UUID PRIMARY KEY,
            "identifier" TEXT NOT NULL UNIQUE,
            "metadata" JSONB NOT NULL,
            "createdAt" TEXT
        );
    """)

    op.execute(f"""
        CREATE TABLE IF NOT EXISTS {chainlit_schema}.threads (
            "id" UUID PRIMARY KEY,
            "createdAt" TEXT,
            "name" TEXT,
            "userId" UUID,
            "userIdentifier" TEXT,
            "tags" TEXT[],
            "metadata" JSONB,
            FOREIGN KEY ("userId") REFERENCES {chainlit_schema}.users("id") ON DELETE CASCADE
        );
    """)

    op.execute(f"""
        CREATE TABLE IF NOT EXISTS {chainlit_schema}.steps (
            "id" UUID PRIMARY KEY,
            "name" TEXT NOT NULL,
            "type" TEXT NOT NULL,
            "threadId" UUID NOT NULL,
            "parentId" UUID,
            "streaming" BOOLEAN NOT NULL,
            "waitForAnswer" BOOLEAN,
            "isError" BOOLEAN,
            "metadata" JSONB,
            "tags" TEXT[],
            "input" TEXT,
            "output" TEXT,
            "createdAt" TEXT,
            "start" TEXT,
            "end" TEXT,
            "generation" JSONB,
            "showInput" TEXT,
            "language" TEXT,
            "indent" INT,
            "defaultOpen" BOOLEAN,
            FOREIGN KEY ("threadId") REFERENCES {chainlit_schema}.threads("id") ON DELETE CASCADE
        );
    """)

    op.execute(f"""
        CREATE TABLE IF NOT EXISTS {chainlit_schema}.elements (
            "id" UUID PRIMARY KEY,
            "threadId" UUID,
            "type" TEXT,
            "url" TEXT,
            "chainlitKey" TEXT,
            "name" TEXT NOT NULL,
            "display" TEXT,
            "objectKey" TEXT,
            "size" TEXT,
            "page" INT,
            "language" TEXT,
            "forId" UUID,
            "mime" TEXT,
            "props" JSONB,
            FOREIGN KEY ("threadId") REFERENCES {chainlit_schema}.threads("id") ON DELETE CASCADE
        );
    """)

    op.execute(f"""
        CREATE TABLE IF NOT EXISTS {chainlit_schema}.feedbacks (
            "id" UUID PRIMARY KEY,
            "forId" UUID NOT NULL,
            "threadId" UUID NOT NULL,
            "value" INT NOT NULL,
            "comment" TEXT,
            FOREIGN KEY ("threadId") REFERENCES {chainlit_schema}.threads("id") ON DELETE CASCADE
        );
    """)


def downgrade() -> None:
    op.execute(f"DROP SCHEMA IF EXISTS {settings.chainlit_schema} CASCADE;")
    op.execute(f"DROP SCHEMA IF EXISTS {settings.langgraph_schema} CASCADE;")
