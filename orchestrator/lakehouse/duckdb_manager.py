from __future__ import annotations

import re
import threading
from pathlib import Path
from typing import Any

import duckdb

from orchestrator.lakehouse.parquet_io import CORE_TABLES, TABLE_SCHEMAS

FORBIDDEN_SQL_PATTERN = re.compile(
    r"\b("
    r"INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|ATTACH|DETACH|COPY|EXPORT|IMPORT|"
    r"PRAGMA|CALL|LOAD|INSTALL|SET|VACUUM|MERGE|REPLACE|TRUNCATE|EXEC|EXECUTE|"
    r"GRANT|REVOKE|BEGIN|COMMIT|ROLLBACK"
    r")\b",
    re.IGNORECASE,
)

VIEW_PREFIX = "v_"


def _pa_type_to_duckdb(pa_type_str: str) -> str:
    if pa_type_str == "bool":
        return "BOOLEAN"
    if pa_type_str == "int64":
        return "BIGINT"
    if pa_type_str == "double":
        return "DOUBLE"
    if pa_type_str.startswith("list<item: string"):
        return "VARCHAR[]"
    if pa_type_str.startswith("list<item: double"):
        return "DOUBLE[]"
    return "VARCHAR"


def _strip_sql_comments(sql: str) -> str:
    no_block = re.sub(r"/\*.*?\*/", " ", sql, flags=re.DOTALL)
    no_line = re.sub(r"--[^\r\n]*", " ", no_block)
    return no_line.strip()


def validate_readonly_sql(sql: str) -> str:
    """Validate that a SQL query is strictly a single read-only SELECT/WITH statement."""
    if not sql or not sql.strip():
        raise ValueError("SQL query must not be empty.")
    cleaned = _strip_sql_comments(sql).rstrip().rstrip(";").strip()
    if not cleaned:
        raise ValueError("SQL query contains only comments or whitespace.")
    if ";" in cleaned:
        raise ValueError("Multiple SQL statements are forbidden.")
    upper_head = cleaned.lstrip().upper()
    if not (upper_head.startswith("SELECT") or upper_head.startswith("WITH")):
        raise ValueError("Only read-only SELECT or WITH queries are permitted.")
    match = FORBIDDEN_SQL_PATTERN.search(cleaned)
    if match:
        raise ValueError(f"Forbidden SQL keyword detected: {match.group(1).upper()}")
    return cleaned


class DuckDBLakehouseManager:
    """Thread-safe DuckDB federated lakehouse manager backed by run-partitioned Parquet files."""

    def __init__(self, pipeline_root: str | Path) -> None:
        self.pipeline_root = Path(pipeline_root)
        self.pipeline_root.mkdir(parents=True, exist_ok=True)
        self.db_path = self.pipeline_root / "pipeline_lake.duckdb"
        self._lock = threading.RLock()
        self.refresh_views()

    def _find_table_files(self, table_name: str) -> list[Path]:
        if table_name == "runs":
            candidates = sorted(self.pipeline_root.glob("*/runs.parquet"))
        else:
            candidates = sorted(self.pipeline_root.glob(f"*/{table_name}/**/*.parquet"))
        return [p for p in candidates if ".tmp.parquet" not in p.name]

    def _build_empty_view_sql(self, table_name: str) -> str:
        schema = TABLE_SCHEMAS[table_name]
        cols = ", ".join(
            f"CAST(NULL AS {_pa_type_to_duckdb(str(field.type))}) AS {field.name}"
            for field in schema
        )
        return f"CREATE OR REPLACE VIEW {VIEW_PREFIX}{table_name} AS SELECT {cols} WHERE FALSE"

    def refresh_views(self) -> dict[str, int]:
        """Create or refresh all 8 federated v_* views over existing Parquet partitions."""
        file_counts: dict[str, int] = {}
        with self._lock:
            conn = duckdb.connect(str(self.db_path))
            try:
                for table_name in CORE_TABLES:
                    files = self._find_table_files(table_name)
                    file_counts[table_name] = len(files)
                    view_name = f"{VIEW_PREFIX}{table_name}"
                    if files:
                        posix_list = ", ".join(
                            "'" + f.as_posix().replace("'", "''") + "'" for f in files
                        )
                        sql = (
                            f"CREATE OR REPLACE VIEW {view_name} AS "
                            f"SELECT * FROM read_parquet([{posix_list}], union_by_name=true)"
                        )
                    else:
                        sql = self._build_empty_view_sql(table_name)
                    conn.execute(sql)
            finally:
                conn.close()
        return file_counts

    def query_sql(self, sql: str, limit: int = 500) -> dict[str, Any]:
        """Execute a strictly validated read-only SELECT/WITH SQL query against the lakehouse."""
        cleaned = validate_readonly_sql(sql)
        safe_limit = max(1, min(int(limit), 5000))
        with self._lock:
            self.refresh_views()
            conn = duckdb.connect(str(self.db_path), read_only=True)
            try:
                wrapped = f"SELECT * FROM ({cleaned}) AS _q LIMIT {safe_limit}"
                cursor = conn.execute(wrapped)
                columns = [desc[0] for desc in (cursor.description or [])]
                raw_rows = cursor.fetchall()
            finally:
                conn.close()

        rows = [
            {col: _json_safe(val) for col, val in zip(columns, row)}
            for row in raw_rows
        ]
        return {
            "sql": cleaned,
            "columns": columns,
            "rows": rows,
            "row_count": len(rows),
        }

    def list_views(self) -> list[str]:
        return [f"{VIEW_PREFIX}{t}" for t in CORE_TABLES]


def _json_safe(val: Any) -> Any:
    if hasattr(val, "isoformat"):
        return val.isoformat()
    if isinstance(val, (list, tuple)):
        return [_json_safe(x) for x in val]
    if isinstance(val, dict):
        return {str(k): _json_safe(v) for k, v in val.items()}
    return val
