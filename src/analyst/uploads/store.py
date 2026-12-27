"""Uploaded CSVs: who owns them, where they are, and when they end."""

import asyncio
import datetime
import re
import secrets
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

from psycopg.rows import class_row
from psycopg_pool import AsyncConnectionPool

from analyst.databases.base import DatabaseGone
from analyst.databases.sqlite import SqliteDatabase
from analyst.uploads.csv_import import ImportedTable, clean_name, import_csv

MAX_FILE_BYTES = 10 * 1024 * 1024
MAX_NAME_LENGTH = 100

UPLOAD_ID = re.compile(r"u_[0-9a-f]{32}")
OWN_FILE = re.compile(r"u_[0-9a-f]{32}\.(sqlite|part)")

# The schema and the values of this many uploads stay in memory
MAX_OPEN = 5
# A column of a sample database is left out of the value search by its size. An upload could have
# 100 columns just below that limit and fill the server's memory
MAX_INDEXED_VALUES = 100_000


@dataclass(frozen=True)
class Upload:
    id: str
    name: str
    file_path: str
    expires_at: datetime.datetime


@dataclass
class UploadedDatabase(SqliteDatabase):
    """Checks its age each time its file is opened, so not even a run that already works can read
    an upload that has expired."""

    expires_at: datetime.datetime = field(kw_only=True)

    def _connect(self):
        if datetime.datetime.now(datetime.UTC) >= self.expires_at or not self.path.exists():
            raise DatabaseGone
        return super()._connect()


class UploadStore:
    def __init__(self, pool: AsyncConnectionPool, folder: Path) -> None:
        self._pool = pool
        self.folder = folder
        self._open: OrderedDict[str, UploadedDatabase] = OrderedDict()
        self._one_at_a_time = asyncio.Lock()  # an import keeps the processor busy

    async def create(
        self, session_id: str, file_name: str, csv: Path
    ) -> tuple[Upload, ImportedTable]:
        """Import a CSV. Raises BadCsv."""
        upload_id = f"u_{secrets.token_hex(16)}"
        path, unfinished = (self.folder / f"{upload_id}.{end}" for end in ("sqlite", "part"))

        def work() -> ImportedTable:
            self.folder.mkdir(parents=True, exist_ok=True)
            try:
                table = import_csv(csv, unfinished, file_name)
                unfinished.rename(path)
                return table
            finally:
                unfinished.unlink(missing_ok=True)

        async with self._one_at_a_time:
            table = await asyncio.to_thread(work)
        name = clean_name(file_name, MAX_NAME_LENGTH) or "Upload"
        async with (
            self._pool.connection() as connection,
            connection.cursor(row_factory=class_row(Upload)) as cursor,
        ):
            # If this fails, the cleanup job finds a file that belongs to nobody
            await cursor.execute(
                "INSERT INTO uploads (id, session_id, name, file_path, size_bytes)"
                " VALUES (%s, %s, %s, %s, %s) RETURNING id, name, file_path, expires_at",
                [upload_id, session_id, name, str(path), path.stat().st_size],
            )
            return await cursor.fetchone(), table

    async def list(self, session_id: str) -> list[Upload]:
        async with (
            self._pool.connection() as connection,
            connection.cursor(row_factory=class_row(Upload)) as cursor,
        ):
            await cursor.execute(
                "SELECT id, name, file_path, expires_at FROM uploads"
                " WHERE session_id = %s AND expires_at > now() ORDER BY created_at DESC",
                [session_id],
            )
            uploads = await cursor.fetchall()
        # A server without a lasting disk loses the files when it restarts
        return [upload for upload in uploads if Path(upload.file_path).exists()]

    async def open(self, database_id: str, session_id: str | None) -> SqliteDatabase | None:
        """An upload of this session, or None if there is no such one (any more)."""
        if session_id is None or not UPLOAD_ID.fullmatch(database_id):
            return None
        upload = next((u for u in await self.list(session_id) if u.id == database_id), None)
        if upload is None:
            self._open.pop(database_id, None)
            return None
        database = self._open.pop(database_id, None) or UploadedDatabase(
            upload.id,
            Path(upload.file_path),
            max_indexed_values=MAX_INDEXED_VALUES,
            expires_at=upload.expires_at,
        )
        self._open[database_id] = database  # the most recently used is last
        while len(self._open) > MAX_OPEN:
            self._open.popitem(last=False)
        return database

    async def delete_expired(self) -> int:
        async with self._pool.connection() as connection:
            rows = await connection.execute(
                "SELECT id, file_path FROM uploads WHERE expires_at <= now()"
            )
            expired = await rows.fetchall()
            for upload_id, path in expired:
                self._open.pop(upload_id, None)
                Path(path).unlink(missing_ok=True)
            # Files first: if this stops halfway, the rows are still there for the next time
            await connection.execute(
                "DELETE FROM uploads WHERE id = ANY(%s)", [[upload_id for upload_id, _ in expired]]
            )
        return len(expired) + await self._delete_ownerless_files()

    async def _delete_ownerless_files(self) -> int:
        """Files of an upload that was interrupted. Anything else in the folder is left alone."""
        if not self.folder.is_dir():
            return 0
        an_hour_ago = datetime.datetime.now().timestamp() - 3600
        old = [
            path
            for path in self.folder.iterdir()
            if OWN_FILE.fullmatch(path.name) and path.stat().st_mtime < an_hour_ago
        ]
        async with self._pool.connection() as connection:
            rows = await connection.execute("SELECT id FROM uploads")
            known = {upload_id for (upload_id,) in await rows.fetchall()}
        ownerless = [path for path in old if path.stem not in known]
        for path in ownerless:
            path.unlink(missing_ok=True)
        return len(ownerless)
