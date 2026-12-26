"""Each step remembers its model calls, so the totals of a run are the sums of its steps."""

from alembic import op

revision = "0003"
down_revision = "0002"


def upgrade() -> None:
    op.execute("""
        ALTER TABLE run_steps ADD COLUMN model_calls int NOT NULL DEFAULT 0
            CHECK (model_calls >= 0)
    """)
