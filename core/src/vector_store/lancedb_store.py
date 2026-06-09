from __future__ import annotations

"""
LanceDB 封装：
- 默认使用本地目录 ./artifacts/lance_db
- schema 参考需求：vector(EMB_DIM)、text、doc_id、source_type、tags、created_at、title、pos
"""

from typing import List, Dict, Any, Optional
import os
from pathlib import Path

from src.utils.app_paths import get_app_root, get_artifacts_root
import lancedb
from lancedb.pydantic import LanceModel, Vector
from pydantic import Field


def _vector_dim_from_schema(schema) -> Optional[int]:
    """从 schema 中读取向量维度。"""
    try:
        field = schema.field("vector")
        size = getattr(field.type, "list_size", None)
        return int(size) if size is not None else None
    except Exception:
        return None


def _resolve_lance_uri(uri: str | None) -> str:
    """解析 LanceDB 目录路径。"""
    if not uri:
        return str(get_artifacts_root() / "lance_db")
    p = Path(uri)
    if not p.is_absolute():
        return str((get_app_root() / p).resolve())
    return str(p)


def get_lance_table(uri: str, name: str, dim: int):
    """获取或创建 LanceDB 表与 Schema。"""
    db = lancedb.connect(uri)

    class Chunk(LanceModel):
        vector: Vector(dim)
        text: str
        source: str = Field(default="")
        doc_id: str = Field(default="")
        source_type: str = Field(default="")
        tags: str = Field(default="")
        created_at: str = Field(default="")
        title: str = Field(default="")
        pos: int = Field(default=0)
        chunk_hash: str = Field(default="")

    if name in db.table_names():
        tbl = db.open_table(name)
        existing_dim = _vector_dim_from_schema(getattr(tbl, "schema", None))
        if existing_dim and existing_dim != dim:
            print(f"[LanceDB] vector dim mismatch ({existing_dim} != {dim}), resetting table {name}.")
            try:
                db.drop_table(name)
            except Exception as e:
                raise RuntimeError(f"Failed to drop LanceDB table {name} for dim mismatch: {e}")
            tbl = db.create_table(name, schema=Chunk, mode="overwrite")
    else:
        tbl = db.create_table(name, schema=Chunk, mode="overwrite")
    return tbl, Chunk


class LanceVectorStore:
    """LanceDB 向量存储封装。"""
    def __init__(self, name: str, dim: int, uri: str | None = None, reset: bool = False):
        """初始化向量表与本地目录。"""
        self.uri = _resolve_lance_uri(uri or os.getenv("LANCE_URI"))
        os.makedirs(self.uri, exist_ok=True)
        self.name = name
        self.dim = dim
        if reset:
            # 尝试删除旧表
            try:
                db_tmp = lancedb.connect(self.uri)
                if name in db_tmp.table_names():
                    db_tmp.drop_table(name)
            except Exception:
                pass
        self.table, self.Chunk = get_lance_table(self.uri, name, dim)
        try:
            self._columns = set(self.table.schema.names)
        except Exception:
            self._columns = set()

    def add_embeddings(self, vectors: List[List[float]], payloads: List[Dict[str, Any]]):
        """写入向量与元数据。"""
        if len(vectors) != len(payloads):
            raise ValueError("vectors/payloads length mismatch")
        rows = []
        for v, p in zip(vectors, payloads):
            rows.append(
                self.Chunk(
                    vector=v,
                    text=p.get("text", ""),
                    source=p.get("source", ""),
                    doc_id=p.get("doc_id", ""),
                    source_type=p.get("source_type", ""),
                    tags=p.get("tags", ""),
                    created_at=p.get("created_at", ""),
                    title=p.get("title", ""),
                    pos=int(p.get("pos", 0)),
                    chunk_hash=p.get("chunk_hash", ""),
                )
            )
        self.table.add(rows)

    def search(self, vector: List[float], top_k: int = 8) -> List[Dict[str, Any]]:
        """按向量检索 top_k 结果。"""
        res = (
            self.table.search(vector)
            .limit(top_k)
            .select(
                self._select_columns(
                    [
                        "text",
                        "source",
                        "doc_id",
                        "source_type",
                        "tags",
                        "created_at",
                        "title",
                        "pos",
                        "chunk_hash",
                    ]
                )
                + ["_distance"]
            )
            .to_list()
        )
        # 规范化输出，把 _distance 作为 score（越小距离越近；如需相似度可取负值或自行转换）
        hits: List[Dict[str, Any]] = []
        for r in res:
            r = dict(r)
            dist = r.pop("_distance", None)
            r["score"] = -float(dist) if dist is not None else 0.0
            hits.append(r)
        return hits

    def fetch_by_doc_and_positions(self, doc_id: str, positions: List[int]) -> List[Dict[str, Any]]:
        """
        按 doc_id + 指定 pos 批量拉取文本块，用于邻居拼接等场景。
        """
        if not positions:
            return []
        uniq_positions = sorted({int(p) for p in positions if p is not None})
        if not uniq_positions:
            return []
        cols = self._select_columns(
            ["text", "source", "doc_id", "source_type", "tags", "created_at", "title", "pos", "chunk_hash"]
        )
        try:
            df = self.table.to_pandas()
            if cols:
                df = df[cols]
            filtered = df[(df["doc_id"] == doc_id) & (df["pos"].isin(uniq_positions))]
            return filtered.to_dict(orient="records")
        except Exception:
            # 兼容未安装 pandas 或老版本 lance
            try:
                arr = self.table.to_arrow()
                if cols:
                    arr = arr.select(cols)
                hits = []
                for r in arr.to_pylist():
                    if r.get("doc_id") == doc_id and r.get("pos") in uniq_positions:
                        hits.append(dict(r))
                return hits
            except Exception:
                return []

    def _select_columns(self, columns: List[str]) -> List[str]:
        """
        返回表中实际存在的列，兼容历史 schema。
        """
        if not getattr(self, "_columns", None):
            try:
                self._columns = set(self.table.schema.names)
            except Exception:
                self._columns = set()
        return [c for c in columns if c in self._columns]

    def list_hashes(self) -> set[str]:
        """获取当前表中的 chunk_hash 集合，用于去重。"""
        try:
            hashes = self.table.to_pandas(columns=["chunk_hash"])["chunk_hash"].dropna().astype(str).tolist()
            return set(hashes)
        except Exception:
            return set()

    def list_rows(self, columns: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        """
        读取表内行数据（可选列），用于元数据扫描等轻量操作。
        """
        cols = self._select_columns(columns) if columns else None
        try:
            df = self.table.to_pandas()
            if cols:
                df = df[cols]
            return df.to_dict(orient="records")
        except Exception:
            try:
                arr = self.table.to_arrow()
                if cols:
                    arr = arr.select(cols)
                return arr.to_pylist()
            except Exception:
                return []

    def delete_by_doc_id(self, doc_id: str) -> bool:
        """
        按 doc_id 删除所有对应行。
        """
        if not doc_id:
            return False
        if "doc_id" not in getattr(self, "_columns", set()):
            try:
                self._columns = set(self.table.schema.names)
            except Exception:
                self._columns = set()
        if "doc_id" not in self._columns:
            return False
        safe_doc = doc_id.replace("'", "''")
        try:
            self.table.delete(f"doc_id = '{safe_doc}'")
            return True
        except Exception:
            return False

    def drop(self):
        """删除本地表目录。"""
        path = os.path.join(self.uri, self.name)
        if os.path.exists(path):
            import shutil
            shutil.rmtree(path, ignore_errors=True)
