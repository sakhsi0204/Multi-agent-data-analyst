"""The databases that can be asked, and what is in them."""

import asyncio
import datetime
import shutil
import tempfile
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, Request, UploadFile, status
from pydantic import BaseModel, ConfigDict

from analyst.api.errors import ApiError, documented
from analyst.api.limits import CountUpload
from analyst.api.session import CurrentSession, KeptSession
from analyst.uploads.csv_import import BadCsv
from analyst.uploads.store import MAX_FILE_BYTES, Upload

router = APIRouter(prefix="/databases", tags=["databases"])


class DatabaseInfo(BaseModel):
    id: str
    name: str
    kind: Literal["sample", "upload"]
    expires_at: datetime.datetime | None = None  # only for uploads


class DatabaseList(BaseModel):
    databases: list[DatabaseInfo]


class FromAttributes(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class ColumnInfo(FromAttributes):
    name: str
    type: str
    description: str | None
    examples: list[Any]


class ForeignKeyInfo(FromAttributes):
    columns: list[str]
    other_table: str
    other_columns: list[str]


class TableInfo(FromAttributes):
    name: str
    columns: list[ColumnInfo]
    primary_key: list[str]
    foreign_keys: list[ForeignKeyInfo]


class Schema(BaseModel):
    tables: list[TableInfo]


class UploadedInfo(DatabaseInfo):
    table: str
    columns: list[str]
    rows: int


def describe(upload: Upload) -> dict[str, Any]:
    return {
        "id": upload.id,
        "name": upload.name,
        "kind": "upload",
        "expires_at": upload.expires_at,
    }


@router.get(
    "", summary="List the sample databases and your uploads", response_model_exclude_none=True
)
async def list_databases(request: Request, session: CurrentSession) -> DatabaseList:
    state = request.app.state
    samples = [
        DatabaseInfo(id=name, name=name.replace("_", " ").title(), kind="sample")
        for name in state.databases
    ]
    uploads = await state.uploads.list(session) if session else []
    return DatabaseList(databases=[*samples, *(DatabaseInfo(**describe(u)) for u in uploads)])


@router.post(
    "/upload",
    summary="Upload a CSV",
    status_code=status.HTTP_201_CREATED,
    responses=documented("VALIDATION_FAILED", "TOO_LARGE", "RATE_LIMITED"),
)
async def upload(
    request: Request, file: UploadFile, session: KeptSession, count: CountUpload
) -> UploadedInfo:
    """At most 10 MB and 100 columns, UTF-8, with a header row. It is deleted after 24 hours."""
    if unknown := set(await request.form()) - {"file"}:
        raise ApiError(
            "VALIDATION_FAILED",
            errors=[{"field": name, "message": "Unknown field"} for name in sorted(unknown)],
        )
    if file.size > MAX_FILE_BYTES:
        raise ApiError("TOO_LARGE", "The file is larger than 10 MB.")
    count()  # an unusable file counts too: reading it is the expensive part
    with tempfile.NamedTemporaryFile(suffix=".csv") as copy:
        await asyncio.to_thread(shutil.copyfileobj, file.file, copy)
        copy.flush()
        try:
            created, table = await request.app.state.uploads.create(
                session, file.filename or "", Path(copy.name)
            )
        except BadCsv as error:
            errors = [{"field": "file", "message": str(error)}]
            raise ApiError("VALIDATION_FAILED", str(error), errors=errors) from None
    return UploadedInfo(
        **describe(created), table=table.name, columns=table.columns, rows=table.rows
    )


@router.get(
    "/{database_id}/schema",
    summary="Tables, columns, types and example values",
    responses=documented("NOT_FOUND", "DATABASE_UNAVAILABLE"),
)
async def schema(request: Request, database_id: str, session: CurrentSession) -> Schema:
    state = request.app.state
    database = state.databases.get(database_id) or await state.uploads.open(database_id, session)
    if database is None:
        raise ApiError("NOT_FOUND")
    return Schema(tables=[TableInfo.model_validate(table) for table in await database.tables()])
