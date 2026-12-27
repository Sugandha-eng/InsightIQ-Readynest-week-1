"""SQLite persistence for dataset imports, records, and analysis summaries."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from contextlib import contextmanager
from typing import Any

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import (
    Boolean,
    DateTime,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
    create_engine,
    event,
    func,
    select,
)
from sqlalchemy.engine import Engine, URL, make_url
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DATABASE_PATH = ROOT_DIR / "data" / "insightiq.db"
load_dotenv(ROOT_DIR / ".env")


class DatabaseIntegrationError(RuntimeError):
    """Raised when a database operation or dataset serialization fails."""


class Base(DeclarativeBase):
    """Base class for InsightIQ's SQLAlchemy models."""


class Dataset(Base):
    __tablename__ = "datasets"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    content_hash: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    source_type: Mapped[str] = mapped_column(String(32), nullable=False)
    row_count: Mapped[int] = mapped_column(Integer, nullable=False)
    column_count: Mapped[int] = mapped_column(Integer, nullable=False)
    schema_json: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
        nullable=False,
    )


class DatasetRecord(Base):
    __tablename__ = "dataset_records"

    dataset_id: Mapped[int] = mapped_column(
        ForeignKey("datasets.id", ondelete="CASCADE"),
        primary_key=True,
    )
    record_index: Mapped[int] = mapped_column(Integer, primary_key=True)
    row_json: Mapped[str] = mapped_column(Text, nullable=False)


class DatasetUpload(Base):
    __tablename__ = "dataset_upload_history"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    dataset_id: Mapped[int] = mapped_column(
        ForeignKey("datasets.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    source_name: Mapped[str] = mapped_column(String(255), nullable=False)
    source_type: Mapped[str] = mapped_column(String(32), nullable=False)
    row_count: Mapped[int] = mapped_column(Integer, nullable=False)
    records_inserted: Mapped[int] = mapped_column(Integer, nullable=False)
    is_duplicate_import: Mapped[bool] = mapped_column(Boolean, nullable=False)
    uploaded_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )


class AnalysisSummary(Base):
    __tablename__ = "analysis_summaries"
    __table_args__ = (
        UniqueConstraint(
            "dataset_id",
            "summary_type",
            "filter_hash",
            name="uq_analysis_dataset_type_filter",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    dataset_id: Mapped[int] = mapped_column(
        ForeignKey("datasets.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    summary_type: Mapped[str] = mapped_column(String(80), nullable=False)
    filter_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    summary_json: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
        nullable=False,
    )


@dataclass(frozen=True)
class DatasetImportResult:
    dataset_id: int
    upload_id: int
    inserted_records: int
    total_records: int
    is_duplicate_import: bool


def create_database(database_url: str | Path | None = None) -> Engine:
    """Create the SQLite file and all tables if they do not already exist."""
    return get_engine(database_url)


def get_engine(database_url: str | Path | None = None) -> Engine:
    """Return a cached SQLAlchemy engine and ensure the schema exists."""
    normalized_url = _normalize_database_url(database_url)
    try:
        return _engine_for_url(normalized_url)
    except SQLAlchemyError as error:
        raise DatabaseIntegrationError(
            f"Could not initialize the InsightIQ database: {error}"
        ) from error


def import_dataset(
    dataframe: pd.DataFrame,
    source_name: str,
    source_type: str = "upload",
    database_url: str | Path | None = None,
) -> DatasetImportResult:
    """Persist dataset metadata, records, and one upload-history event.

    Dataset content is identified by its schema and serialized rows. Reimporting
    identical data reuses the dataset and does not insert duplicate records, but
    still creates a history entry for the import attempt.
    """
    _require_dataframe(dataframe)
    if len(dataframe.columns) == 0:
        raise DatabaseIntegrationError("Cannot persist a dataset with no columns.")
    if not source_name.strip():
        raise DatabaseIntegrationError("A source name is required for dataset imports.")
    if not source_type.strip():
        raise DatabaseIntegrationError("A source type is required for dataset imports.")
    if dataframe.columns.astype(str).duplicated().any():
        raise DatabaseIntegrationError("Dataset columns must have unique names.")

    try:
        rows = _serialize_rows(dataframe)
        schema = [
            {"column": str(column), "data_type": str(dtype)}
            for column, dtype in dataframe.dtypes.items()
        ]
        content_hash = _dataset_hash(schema, rows)
        schema_json = json.dumps(schema, ensure_ascii=False, separators=(",", ":"))
        with sessionmaker(bind=get_engine(database_url), expire_on_commit=False)() as session:
            with session.begin():
                dataset = session.scalar(
                    select(Dataset).where(Dataset.content_hash == content_hash)
                )
                is_duplicate = dataset is not None
                inserted_records = 0
                if dataset is None:
                    dataset = Dataset(
                        content_hash=content_hash,
                        name=source_name,
                        source_type=source_type,
                        row_count=len(dataframe),
                        column_count=len(dataframe.columns),
                        schema_json=schema_json,
                    )
                    session.add(dataset)
                    session.flush()
                    session.add_all(
                        DatasetRecord(
                            dataset_id=dataset.id,
                            record_index=index,
                            row_json=json.dumps(
                                row,
                                ensure_ascii=False,
                                separators=(",", ":"),
                                allow_nan=False,
                            ),
                        )
                        for index, row in enumerate(rows)
                    )
                    inserted_records = len(rows)

                upload = DatasetUpload(
                    dataset_id=dataset.id,
                    source_name=source_name,
                    source_type=source_type,
                    row_count=len(dataframe),
                    records_inserted=inserted_records,
                    is_duplicate_import=is_duplicate,
                )
                session.add(upload)
                session.flush()
                result = DatasetImportResult(
                    dataset_id=dataset.id,
                    upload_id=upload.id,
                    inserted_records=inserted_records,
                    total_records=len(dataframe),
                    is_duplicate_import=is_duplicate,
                )
        return result
    except DatabaseIntegrationError:
        raise
    except (SQLAlchemyError, TypeError, ValueError, OverflowError) as error:
        raise DatabaseIntegrationError(
            f"Could not import dataset '{source_name}': {error}"
        ) from error


def get_dataset(
    dataset_id: int,
    database_url: str | Path | None = None,
) -> dict[str, Any] | None:
    """Read dataset metadata by ID."""
    with _session(database_url) as session:
        dataset = session.get(Dataset, dataset_id)
        return _dataset_to_dict(dataset) if dataset else None


def list_datasets(database_url: str | Path | None = None) -> list[dict[str, Any]]:
    """List saved datasets, newest first."""
    with _session(database_url) as session:
        datasets = session.scalars(
            select(Dataset).order_by(Dataset.created_at.desc(), Dataset.id.desc())
        ).all()
        return [_dataset_to_dict(dataset) for dataset in datasets]


def update_dataset(
    dataset_id: int,
    *,
    name: str | None = None,
    source_type: str | None = None,
    database_url: str | Path | None = None,
) -> dict[str, Any] | None:
    """Update dataset display metadata; return None if the ID does not exist."""
    if name is not None and not name.strip():
        raise DatabaseIntegrationError("Dataset name cannot be blank.")
    if source_type is not None and not source_type.strip():
        raise DatabaseIntegrationError("Dataset source type cannot be blank.")
    with _session(database_url) as session:
        with session.begin():
            dataset = session.get(Dataset, dataset_id)
            if dataset is None:
                return None
            if name is not None:
                dataset.name = name.strip()
            if source_type is not None:
                dataset.source_type = source_type.strip()
            dataset.updated_at = datetime.now(timezone.utc)
            session.flush()
            result = _dataset_to_dict(dataset)
        return result


def delete_dataset(
    dataset_id: int,
    database_url: str | Path | None = None,
) -> bool:
    """Delete a dataset and its associated records, imports, and summaries."""
    with _session(database_url) as session:
        with session.begin():
            dataset = session.get(Dataset, dataset_id)
            if dataset is None:
                return False
            session.delete(dataset)
        return True


def get_dataset_records(
    dataset_id: int,
    *,
    limit: int = 1000,
    offset: int = 0,
    database_url: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Read persisted source rows in import order with pagination."""
    if limit < 1 or offset < 0:
        raise DatabaseIntegrationError("Record limit must be positive and offset non-negative.")
    with _session(database_url) as session:
        records = session.scalars(
            select(DatasetRecord)
            .where(DatasetRecord.dataset_id == dataset_id)
            .order_by(DatasetRecord.record_index)
            .limit(limit)
            .offset(offset)
        ).all()
        return [json.loads(record.row_json) for record in records]


def count_dataset_records(
    dataset_id: int,
    database_url: str | Path | None = None,
) -> int:
    """Count stored rows for a dataset."""
    with _session(database_url) as session:
        return int(
            session.scalar(
                select(func.count())
                .select_from(DatasetRecord)
                .where(DatasetRecord.dataset_id == dataset_id)
            )
            or 0
        )


def list_dataset_uploads(
    dataset_id: int | None = None,
    *,
    limit: int = 100,
    database_url: str | Path | None = None,
) -> list[dict[str, Any]]:
    """List recent dataset import history, optionally for a single dataset."""
    if limit < 1:
        raise DatabaseIntegrationError("Upload history limit must be positive.")
    statement = select(DatasetUpload).order_by(DatasetUpload.uploaded_at.desc())
    if dataset_id is not None:
        statement = statement.where(DatasetUpload.dataset_id == dataset_id)
    statement = statement.limit(limit)
    with _session(database_url) as session:
        uploads = session.scalars(statement).all()
        return [_upload_to_dict(upload) for upload in uploads]


def save_analysis_summary(
    dataset_id: int,
    summary_type: str,
    summary: Any,
    *,
    filter_hash: str = "all",
    database_url: str | Path | None = None,
) -> int:
    """Create or update one summary for a dataset, type, and filter state."""
    if not summary_type.strip():
        raise DatabaseIntegrationError("Summary type cannot be blank.")
    if not filter_hash.strip():
        raise DatabaseIntegrationError("Summary filter hash cannot be blank.")
    try:
        summary_json = json.dumps(
            _json_safe(summary),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    except (TypeError, ValueError) as error:
        raise DatabaseIntegrationError(f"Analysis summary is not JSON serializable: {error}") from error

    with _session(database_url) as session:
        with session.begin():
            item = session.scalar(
                select(AnalysisSummary).where(
                    AnalysisSummary.dataset_id == dataset_id,
                    AnalysisSummary.summary_type == summary_type,
                    AnalysisSummary.filter_hash == filter_hash,
                )
            )
            now = datetime.now(timezone.utc)
            if item is None:
                item = AnalysisSummary(
                    dataset_id=dataset_id,
                    summary_type=summary_type,
                    filter_hash=filter_hash,
                    summary_json=summary_json,
                    created_at=now,
                    updated_at=now,
                )
                session.add(item)
            else:
                item.summary_json = summary_json
                item.updated_at = now
            session.flush()
            return item.id


def get_analysis_summary(
    dataset_id: int,
    summary_type: str,
    *,
    filter_hash: str = "all",
    database_url: str | Path | None = None,
) -> dict[str, Any] | None:
    """Read a saved summary for a dataset and filter state."""
    with _session(database_url) as session:
        item = session.scalar(
            select(AnalysisSummary).where(
                AnalysisSummary.dataset_id == dataset_id,
                AnalysisSummary.summary_type == summary_type,
                AnalysisSummary.filter_hash == filter_hash,
            )
        )
        return _summary_to_dict(item) if item else None


def list_analysis_summaries(
    dataset_id: int,
    database_url: str | Path | None = None,
) -> list[dict[str, Any]]:
    """List saved analysis summaries for a dataset."""
    with _session(database_url) as session:
        items = session.scalars(
            select(AnalysisSummary)
            .where(AnalysisSummary.dataset_id == dataset_id)
            .order_by(AnalysisSummary.updated_at.desc())
        ).all()
        return [_summary_to_dict(item) for item in items]


def delete_analysis_summary(
    summary_id: int,
    database_url: str | Path | None = None,
) -> bool:
    """Delete a saved analysis summary by ID."""
    with _session(database_url) as session:
        with session.begin():
            item = session.get(AnalysisSummary, summary_id)
            if item is None:
                return False
            session.delete(item)
        return True


@lru_cache(maxsize=8)
def _engine_for_url(database_url: str) -> Engine:
    url = make_url(database_url)
    connect_args = (
        {"check_same_thread": False, "timeout": 30}
        if url.get_backend_name() == "sqlite"
        else {}
    )
    engine = create_engine(url, connect_args=connect_args, pool_pre_ping=True)
    if url.get_backend_name() == "sqlite":
        is_file_db = url.database not in (None, "", ":memory:")

        @event.listens_for(engine, "connect")
        def _enable_foreign_keys(connection, _record):
            cursor = connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            if is_file_db:
                cursor.execute("PRAGMA journal_mode=WAL")
                cursor.execute("PRAGMA busy_timeout=5000")
            cursor.close()

    Base.metadata.create_all(engine)
    return engine


def _normalize_database_url(database_url: str | Path | None) -> str:
    value = (
        database_url
        or os.environ.get("INSIGHTIQ_DATABASE_URL")
        or os.environ.get("DATABASE_URL")
    )
    if isinstance(value, str):
        value = value.strip() or None
    if value is None:
        path = DEFAULT_DATABASE_PATH
        path.parent.mkdir(parents=True, exist_ok=True)
        return URL.create("sqlite", database=str(path.resolve())).render_as_string(
            hide_password=False
        )
    if isinstance(value, Path):
        path = value.expanduser().resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        return URL.create("sqlite", database=str(path)).render_as_string(hide_password=False)
    if value.startswith("sqlite:"):
        url = make_url(value)
        if url.get_backend_name() == "sqlite" and url.database not in (None, "", ":memory:"):
            raw_db_path = Path(url.database).expanduser()
            resolved_db_path = (
                raw_db_path if raw_db_path.is_absolute() else (ROOT_DIR / raw_db_path)
            ).resolve()
            resolved_db_path.parent.mkdir(parents=True, exist_ok=True)
            return URL.create("sqlite", database=str(resolved_db_path)).render_as_string(
                hide_password=False
            )
        return value
    if "://" in value:
        if value.startswith("postgres://"):
            return "postgresql://" + value[len("postgres://") :]
        return value
    path = Path(value).expanduser()
    resolved = (path if path.is_absolute() else (ROOT_DIR / path)).resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    return URL.create("sqlite", database=str(resolved)).render_as_string(hide_password=False)


@contextmanager
def _session(database_url: str | Path | None):
    try:
        factory = sessionmaker(
            bind=get_engine(database_url),
            expire_on_commit=False,
        )
        with factory() as session:
            yield session
    except DatabaseIntegrationError:
        raise
    except SQLAlchemyError as error:
        raise DatabaseIntegrationError(f"Could not connect to the database: {error}") from error


def _serialize_rows(dataframe: pd.DataFrame) -> list[dict[str, Any]]:
    serialized = dataframe.to_json(
        orient="records",
        date_format="iso",
        date_unit="us",
        default_handler=str,
        double_precision=15,
    )
    rows = json.loads(serialized)
    if not isinstance(rows, list):
        raise DatabaseIntegrationError("Dataset rows could not be serialized as JSON records.")
    return rows


def _dataset_hash(schema: list[dict[str, str]], rows: list[dict[str, Any]]) -> str:
    payload = json.dumps(
        {"schema": schema, "rows": rows},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _json_safe(value: Any) -> Any:
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, pd.DataFrame):
        return [_json_safe(record) for record in _serialize_rows(value)]
    if isinstance(value, pd.Series):
        return _json_safe(value.to_dict())
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _dataset_to_dict(dataset: Dataset) -> dict[str, Any]:
    return {
        "id": dataset.id,
        "content_hash": dataset.content_hash,
        "name": dataset.name,
        "source_type": dataset.source_type,
        "row_count": dataset.row_count,
        "column_count": dataset.column_count,
        "schema": json.loads(dataset.schema_json),
        "created_at": dataset.created_at,
        "updated_at": dataset.updated_at,
    }


def _upload_to_dict(upload: DatasetUpload) -> dict[str, Any]:
    return {
        "id": upload.id,
        "dataset_id": upload.dataset_id,
        "source_name": upload.source_name,
        "source_type": upload.source_type,
        "row_count": upload.row_count,
        "records_inserted": upload.records_inserted,
        "is_duplicate_import": upload.is_duplicate_import,
        "uploaded_at": upload.uploaded_at,
    }


def _summary_to_dict(item: AnalysisSummary) -> dict[str, Any]:
    return {
        "id": item.id,
        "dataset_id": item.dataset_id,
        "summary_type": item.summary_type,
        "filter_hash": item.filter_hash,
        "summary": json.loads(item.summary_json),
        "created_at": item.created_at,
        "updated_at": item.updated_at,
    }


def _require_dataframe(dataframe: pd.DataFrame) -> None:
    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame.")
