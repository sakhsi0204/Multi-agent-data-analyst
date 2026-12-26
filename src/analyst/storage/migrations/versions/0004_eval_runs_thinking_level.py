"""An evaluation run remembers the model's thinking level, because it changes the score."""

from alembic import op

revision = "0004"
down_revision = "0003"


def upgrade() -> None:
    op.execute("ALTER TABLE eval_runs ADD COLUMN thinking_level text NOT NULL DEFAULT 'low'")
    op.execute("ALTER TABLE eval_runs ALTER COLUMN thinking_level DROP DEFAULT")
