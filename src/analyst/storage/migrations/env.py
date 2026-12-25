"""Run by Alembic. migrate.py passes a connection; the alembic command makes its own."""

from alembic import context

from analyst.config import Settings
from analyst.storage.migrate import create_engine


def run(connection) -> None:
    context.configure(connection=connection)
    with context.begin_transaction():
        context.run_migrations()


if "connection" in context.config.attributes:
    run(context.config.attributes["connection"])
else:
    with create_engine(Settings().app_database_url.get_secret_value()).connect() as connection:
        run(connection)
