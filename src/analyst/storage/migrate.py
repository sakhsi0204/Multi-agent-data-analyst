"""Brings the app database up to date. Run it with: python -m analyst.storage.migrate"""

import logging
import time
from pathlib import Path

import sqlalchemy
from alembic import command
from alembic.config import Config
from langgraph.checkpoint.postgres import PostgresSaver

from analyst.config import Settings

logger = logging.getLogger(__name__)

MIGRATIONS = Path(__file__).parent / "migrations"
WAIT_SECONDS = 30


def create_engine(database_url: str) -> sqlalchemy.Engine:
    url = sqlalchemy.make_url(database_url).set(drivername="postgresql+psycopg")
    return sqlalchemy.create_engine(url, poolclass=sqlalchemy.NullPool)


def migrate(database_url: str, wait_seconds: float = WAIT_SECONDS) -> None:
    """Run all missing migrations in one transaction, so a failed one changes nothing.

    LangGraph then brings its own checkpoint tables up to date.
    """
    config = Config()
    config.set_main_option("script_location", str(MIGRATIONS).replace("%", "%%"))
    connection = connect(create_engine(database_url), wait_seconds)
    with connection, connection.begin():
        config.attributes["connection"] = connection
        command.upgrade(config, "head")
    with PostgresSaver.from_conn_string(database_url) as checkpointer:
        checkpointer.setup()


def connect(engine: sqlalchemy.Engine, wait_seconds: float) -> sqlalchemy.Connection:
    """Wait for a database that is still starting or, on Neon, waking up."""
    deadline = time.monotonic() + wait_seconds
    while True:
        try:
            return engine.connect()
        except sqlalchemy.exc.OperationalError:
            if time.monotonic() > deadline:
                raise
            logger.warning("Waiting for the app database")
            time.sleep(1)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    migrate(Settings().app_database_url.get_secret_value())
    logger.info("The app database is up to date")
