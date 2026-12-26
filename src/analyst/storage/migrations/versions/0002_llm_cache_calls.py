"""A stored answer remembers how many model calls it took: 2 if the first reply was invalid."""

from alembic import op

revision = "0002"
down_revision = "0001"


def upgrade() -> None:
    op.execute("""
        ALTER TABLE llm_cache ADD COLUMN calls int NOT NULL DEFAULT 1 CHECK (calls BETWEEN 1 AND 2)
    """)
