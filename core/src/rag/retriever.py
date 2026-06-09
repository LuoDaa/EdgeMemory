from __future__ import annotations



"""
RAG 检索器：
- 使用本地 llama-server 嵌入接口
- 使用 LanceDB 存储/查询向量
- 提供统一的检索、邻居获取、索引构建接口
"""



import hashlib

import os

import datetime

import subprocess

import time

import threading

import json

from pathlib import Path

from collections import OrderedDict

from typing import Any, List, Tuple, Optional



import numpy as np

import requests

from langchain_core.documents import Document



from src.vector_store.lancedb_store import LanceVectorStore

from src.utils.app_paths import get_app_root, get_artifacts_root
from src.utils.emb_lock import emb_global_lock
from src.utils.llm_guard import emb_guard
from src.utils.llama_server import split_text_sliding_window_with_counts, wait_for_free_slot, tokenize_count

from src.utils.subprocess_utils import run_hidden

try:

    from src.utils.emb_watchdog import record_failure as _record_emb_failure

except Exception:

    _record_emb_failure = None

try:

    from src.utils.emb_watchdog import in_cooldown as _emb_in_cooldown

except Exception:

    _emb_in_cooldown = None





class _TtlLruCache:

    def __init__(self, *, maxsize: int, ttl_s: int) -> None:

        self.maxsize = int(maxsize)

        self.ttl_s = int(ttl_s)

        self._lock = threading.Lock()

        self._data: "OrderedDict[str, tuple[float, np.ndarray]]" = OrderedDict()



    @staticmethod

    def make_key(model: str, endpoint: str, text: str) -> str:

        raw = f"{model}|{endpoint}|{text}".encode("utf-8", errors="ignore")

        return hashlib.sha1(raw).hexdigest()



    def get(self, key: str) -> Optional[np.ndarray]:

        now = time.time()

        with self._lock:

            item = self._data.get(key)

            if item is None:

                return None

            exp, vec = item

            if exp <= now:

                self._data.pop(key, None)

                return None

            self._data.move_to_end(key)

            return vec



    def set(self, key: str, vec: np.ndarray) -> None:

        if self.maxsize <= 0 or self.ttl_s <= 0:

            return

        if vec is None or getattr(vec, "size", 0) == 0:

            return

        exp = time.time() + float(self.ttl_s)

        with self._lock:

            self._data[key] = (exp, vec.astype("float32"))

            self._data.move_to_end(key)

            while len(self._data) > self.maxsize:

                self._data.popitem(last=False)





_QUERY_EMB_CACHE: Optional[_TtlLruCache] = None



# --------- 模型配置 ---------

# 使用本地 llama-server 嵌入服务，避免 HuggingFace 依赖
LLAMA_EMB_ENDPOINT = os.getenv("LLAMA_EMB_ENDPOINT", "http://127.0.0.1:8081/v1").rstrip("/")

LLAMA_EMB_MODEL = os.getenv("LLAMA_EMB_MODEL", "bge-small-zh-v1.5")

# 默认维度：bge-small-zh-v1.5=512

DEFAULT_EMB_DIM = 512

EMB_DIM = int(os.getenv("EMB_DIM", str(DEFAULT_EMB_DIM)))

EMB_MAX_CHARS = int(os.getenv("EMB_MAX_CHARS", "400"))

EMB_RESOURCE_GUARD = os.getenv("EMB_RESOURCE_GUARD", "true").lower() in {"1", "true", "yes", "on"}

EMB_CPU_MAX = float(os.getenv("EMB_CPU_MAX", "40"))

EMB_GPU_MAX = float(os.getenv("EMB_GPU_MAX", "40"))

EMB_RESOURCE_MAX_WAIT = float(os.getenv("EMB_RESOURCE_MAX_WAIT", "8"))

EMB_RESOURCE_SLEEP = float(os.getenv("EMB_RESOURCE_SLEEP", "0.5"))

EMB_RESOURCE_ACTION = os.getenv("EMB_RESOURCE_ACTION", "skip").lower()

EMB_BATCH_SIZE = int(os.getenv("EMB_BATCH_SIZE", "1"))

EMB_CHUNK_MAX_TOKENS = int(os.getenv("EMB_CHUNK_MAX_TOKENS", "192"))

EMB_CHUNK_STRIDE_TOKENS = int(os.getenv("EMB_CHUNK_STRIDE_TOKENS", "0"))

EMB_SLOTS_ENABLED = os.getenv("EMB_SLOTS_ENABLED", "true").strip().lower() in {"1", "true", "yes", "on"}



# --------- 存储配置 ---------

# LanceDB 目录与表名，可通过环境变量覆盖

def _resolve_lance_uri(uri: str | None) -> str:

    if not uri:

        return str(get_artifacts_root() / "lance_db")

    p = Path(uri)

    if not p.is_absolute():

        return str((get_app_root() / p).resolve())

    return str(p)





DEFAULT_VECTOR_URI = _resolve_lance_uri(os.getenv("LANCE_URI"))

DEFAULT_TABLE = os.getenv("LANCE_TABLE", "rag_chunks")





def _limit_to_percent(value: float) -> float:

    if value <= 1.0:

        return value * 100.0

    return value





CPU_MAX_PCT = _limit_to_percent(EMB_CPU_MAX)

GPU_MAX_PCT = _limit_to_percent(EMB_GPU_MAX)





def _read_cpu_percent() -> Optional[float]:

    try:

        import psutil  # type: ignore

    except Exception:

        return None

    try:

        return float(psutil.cpu_percent(interval=0.1))

    except Exception:

        return None





def _read_gpu_percent() -> Optional[float]:

    try:

        proc = run_hidden(

            [

                "nvidia-smi",

                "--query-gpu=utilization.gpu",

                "--format=csv,noheader,nounits",

            ],

            capture_output=True,

            text=True,

            timeout=1,

        )

    except Exception:

        return None

    if proc.returncode != 0:

        return None

    values = []

    for line in proc.stdout.splitlines():

        line = line.strip()

        if not line:

            continue

        try:

            values.append(float(line))

        except Exception:

            continue

    if not values:

        return None

    return max(values)





def _resources_ok() -> bool:

    if not EMB_RESOURCE_GUARD:

        return True

    cpu = _read_cpu_percent()

    gpu = _read_gpu_percent()

    if cpu is not None and cpu > CPU_MAX_PCT:

        return False

    if gpu is not None and gpu > GPU_MAX_PCT:

        return False

    return True





def _wait_for_resources() -> bool:
    """等待资源占用满足阈值。"""

    if not EMB_RESOURCE_GUARD:

        return True

    start = time.time()

    while True:

        if _resources_ok():

            return True

        if EMB_RESOURCE_MAX_WAIT <= 0 or (time.time() - start) >= EMB_RESOURCE_MAX_WAIT:

            return False

        time.sleep(EMB_RESOURCE_SLEEP)





class Retriever:

    """
    向量检索封装类：
      1) 加载嵌入模型
      2) 初始化 LanceDB 存储
      3) 提供构建索引与检索接口
    """



    def __init__(

        self,

        index_dir: str | None = None,

        *,

        reset_index: bool = False,

        vector_uri: str | None = None,

        emb_priority: str | None = None,

    ):

        """
        :param index_dir: 兼容旧参数，若未传 vector_uri 则作为 LanceDB 目录
        :param vector_uri: LanceDB 目录
        :param reset_index: True 时重置表（删除后重建）
        """

        self.index_dir = index_dir

        # 优先级：显式传入 > 环境变量 > 旧参数 > 默认值
        raw_uri = vector_uri or os.getenv("LANCE_URI") or index_dir or DEFAULT_VECTOR_URI

        self.vector_uri = _resolve_lance_uri(raw_uri)



        # ---------- 1. 加载嵌入模型 ----------

        self.llama_emb_endpoint = LLAMA_EMB_ENDPOINT

        self.llama_emb_model = LLAMA_EMB_MODEL

        print(f"[Retriever] Using llama-server embedding model {self.llama_emb_model} at {self.llama_emb_endpoint}")



        # ---------- 2. 初始化 LanceDB ----------
        self.table_name = os.getenv("LANCE_TABLE", DEFAULT_TABLE)

        # 探测一次维度，避免后端切换导致维度不一致
        self.emb_dim = EMB_DIM

        self.emb_max_chars = EMB_MAX_CHARS

        self.emb_batch_size = EMB_BATCH_SIZE

        self.emb_priority = (emb_priority or os.getenv("EMB_PRIORITY") or "foreground").strip().lower()

        self.last_emb_error: Optional[dict] = None

        try:

            probe = self._embed_texts(["dim_probe"])

            if getattr(probe, "shape", (0, 0))[1] > 0:

                self.emb_dim = probe.shape[1]

        except Exception as e:

            print(f"[Retriever] Embed dim probe failed, fallback dim={self.emb_dim}, err={e}")

        self.store = LanceVectorStore(self.table_name, self.emb_dim, uri=self.vector_uri, reset=reset_index)

        # 可选缓存：构建索引时存 Document，便于调试检索
        self.docs: List[Document] = []



    def embed_texts(self, texts: List[str]) -> np.ndarray:

        """

        Public embedding helper for callers outside this module.

        """

        return self._embed_texts(texts)



    # ======================================================================

    #                     构建索引（离线/上传）
    # ======================================================================



    def build_index(self, raw_texts: List[str], metadatas: List[dict]) -> bool:

        """
        生成文本嵌入并写入 LanceDB。
        元数据建议包含：doc_id/title/source_type/tags/created_at/pos
        """

        print(f"[Retriever] Building index for {len(raw_texts)} chunks ...")

        existing_hashes = self.store.list_hashes()  # 读取已存 chunk 的哈希做去重

        seen_hashes: set[str] = set()

        texts_to_add: List[str] = []

        metas_to_add: List[dict] = []

        docs_start = len(self.docs)



        def compute_hash(text: str, doc_id: str) -> str:

            # 用 sha256 计算文本与 doc_id 的哈希

            base = (text or '').strip()

            seed = f"{doc_id}::{base}" if doc_id else base

            return hashlib.sha256(seed.encode('utf-8')).hexdigest()



        for i, t in enumerate(raw_texts):

            meta = metadatas[i] if i < len(metadatas) else {}

            doc_id = str(meta.get('doc_id') or '')

            h = compute_hash(t, doc_id)

            if h in existing_hashes or h in seen_hashes:

                continue

            seen_hashes.add(h)

            meta = dict(meta)

            meta["chunk_hash"] = h

            metas_to_add.append(meta)

            texts_to_add.append(t)

            self.docs.append(Document(page_content=t, metadata=meta))



        if not texts_to_add:

            print("[Retriever] No new chunks to add after dedup.")

            return True



        embeddings = self._embed_texts(texts_to_add)  # 形状: (N, dim)

        if embeddings.size == 0 or embeddings.shape[0] != len(texts_to_add):

            print("[Retriever] embed failed, skip index build.")

            if len(self.docs) > docs_start:

                del self.docs[docs_start:]

            return False

        try:

            norms = np.linalg.norm(embeddings, axis=1)

            if not np.all(np.isfinite(embeddings)) or np.any(norms <= 1e-6):

                print("[Retriever] embed returned invalid/zero vectors, skip index build.")

                if len(self.docs) > docs_start:

                    del self.docs[docs_start:]

                return False

        except Exception:

            print("[Retriever] embed validation failed, skip index build.")

            if len(self.docs) > docs_start:

                del self.docs[docs_start:]

            return False

        payloads = []

        for meta, text in zip(metas_to_add, texts_to_add):

            payloads.append(

                {

                    "text": text,

                    "source": meta.get("source", ""),

                    "doc_id": meta.get("doc_id", ""),

                    "source_type": meta.get("source_type", ""),

                    "tags": meta.get("tags", ""),

                    "created_at": meta.get("created_at", ""),

                    "title": meta.get("title", ""),

                    "pos": meta.get("pos", 0),

                    "chunk_hash": meta.get("chunk_hash", ""),

                }

            )

        # 写入向量与元信息

        self.store.add_embeddings(embeddings.tolist(), payloads)

        return True



    def save(self):

        """
        LanceDB 写入即持久化，此处保留空操作仅为接口对齐。
        """

        print(f"[Retriever] LanceDB persisted at {self.vector_uri}")



    # ======================================================================

    #                     在线检索辅助
    # ======================================================================



    def retrieve(self, query: str, top_k: int = 30, time_range: Optional[Tuple[datetime.datetime, datetime.datetime]] = None) -> List[Document]:

        """
        语义检索入口：编码 query 返回 top_k 文档；若提供 UTC time_range，则在初筛后按 created_at 过滤。
        """

        q_emb = self._embed_texts([query])  # 形状: (1, dim)

        if q_emb.size == 0:

            print("[Retriever] embed returned empty, skip vector search.")

            return []

        docs: List[Document] = []



        # 开启时间过滤时扩大初筛集合，避免因窗口过滤导致空结果
        search_k = max(top_k * 3, top_k) if time_range else top_k

        hits = self.store.search(q_emb[0].tolist(), top_k=search_k)



        def _parse_dt(ts: str | None) -> datetime.datetime | None:

            # 尝试解析 ISO 时间戳；无时区则默认 UTC

            if not ts:

                return None

            try:

                dt = datetime.datetime.fromisoformat(ts)

                if dt.tzinfo is None:

                    dt = dt.replace(tzinfo=datetime.timezone.utc)

                return dt

            except Exception:

                return None



        for h in hits:

            doc = self._to_document(h)

            if time_range:

                start, end = time_range

                ts = _parse_dt(doc.metadata.get("created_at"))

                if ts is None or not (start <= ts < end):

                    continue

            docs.append(doc)



        # 若过滤后为空，回退到不带时间限制的检索结果
        if not docs and time_range:

            hits = self.store.search(q_emb[0].tolist(), top_k=top_k)

            docs = [self._to_document(h) for h in hits]



        print(f"[Retriever] Retrieved {len(docs)} docs for query: {query} (time_filter={'on' if time_range else 'off'})")

        return docs



    def get_neighbors(self, doc_id: str, pos: int, window: int = 2) -> List[Document]:

        """
        获取同一 doc_id 周围的邻近块（默认前后各 window 个），用于上下文拼接。
        """

        if doc_id is None or pos is None:

            return []

        positions = [pos + delta for delta in range(-window, window + 1) if delta != 0 and pos + delta >= 0]

        raw = self.store.fetch_by_doc_and_positions(doc_id, positions)

        raw.sort(key=lambda r: r.get("pos", 0))

        return [self._to_document(r) for r in raw]



    # ======================================================================

    #                     内部工具函数

    # ======================================================================



    def _embed_texts(self, texts: List[str]) -> np.ndarray:

        """
        使用 llama-server 构建向量表示。
        """

        cache_enabled = os.getenv("EDGE_AGENT_QUERY_EMB_CACHE_ENABLE", "true").lower() in {"1", "true", "yes", "on"}

        cache_ttl = int(os.getenv("EDGE_AGENT_QUERY_EMB_CACHE_TTL_SEC", "1800") or 1800)

        cache_max = int(os.getenv("EDGE_AGENT_QUERY_EMB_CACHE_MAX", "512") or 512)

        cache_max_chars = int(os.getenv("EDGE_AGENT_QUERY_EMB_CACHE_MAX_CHARS", "2048") or 2048)

        cache_log = os.getenv("EDGE_AGENT_RAG_CACHE_LOG", "false").lower() in {"1", "true", "yes", "on"}



        # 保留简短的提示封装，稳定检索表现。

        processed: List[str] = []

        raw_for_cache: List[str] = []

        truncated = 0

        for t in texts:

            raw = (t or "").strip()

            prompt = f"为这个句子生成表示用于检索：{raw}"

            if self.emb_max_chars > 0 and len(prompt) > self.emb_max_chars:

                truncated += 1

                prompt = prompt[: self.emb_max_chars]

            processed.append(prompt)

            raw_for_cache.append(raw)

        if truncated:

            print(f"[Retriever] truncated {truncated} embedding input(s) to {self.emb_max_chars} chars")



        def _embed_processed(prompts: List[str]) -> np.ndarray:

            if not prompts:

                return np.zeros((0, self.emb_dim), dtype="float32")

            owners: List[int] = []

            segments: List[str] = []

            seg_tokens: List[int] = []

            window = max(1, EMB_CHUNK_MAX_TOKENS)

            stride = EMB_CHUNK_STRIDE_TOKENS if EMB_CHUNK_STRIDE_TOKENS > 0 else max(1, window // 2)

            for idx, prompt in enumerate(prompts):

                parts = split_text_sliding_window_with_counts(

                    prompt,

                    self.llama_emb_endpoint,

                    model=self.llama_emb_model,

                    max_tokens=window,

                    stride_tokens=stride if stride > 0 else None,

                )

                if not parts:

                    continue

                for part, tok_n in parts:

                    segments.append(part)

                    owners.append(idx)

                    seg_tokens.append(int(tok_n or 0))

            if not segments:

                return np.zeros((0, self.emb_dim), dtype="float32")



            batch_size = self.emb_batch_size if self.emb_batch_size > 0 else len(segments)

            batches: List[np.ndarray] = []

            for i in range(0, len(segments), batch_size):

                batch = segments[i : i + batch_size]

                batch_emb = self._embed_with_llama(batch)

                if batch_emb.shape[0] != len(batch) or batch_emb.size == 0:

                    return np.zeros((0, self.emb_dim), dtype="float32")

                batches.append(batch_emb.astype("float32"))

            seg_emb = np.vstack(batches) if batches else np.zeros((0, self.emb_dim), dtype="float32")

            if seg_emb.size == 0 or seg_emb.shape[0] != len(segments):

                return np.zeros((0, self.emb_dim), dtype="float32")



            out = np.zeros((len(prompts), seg_emb.shape[1]), dtype="float32")

            weights = np.zeros((len(prompts),), dtype="float32")

            for row, owner in enumerate(owners):

                w = float(seg_tokens[row] if row < len(seg_tokens) else 0) or 1.0

                out[owner] += seg_emb[row] * w

                weights[owner] += w

            for i in range(len(prompts)):

                if weights[i] <= 0:

                    return np.zeros((0, self.emb_dim), dtype="float32")

                out[i] /= float(weights[i])

            norms = np.linalg.norm(out, axis=1, keepdims=True)

            if np.any(norms == 0):

                return np.zeros((0, self.emb_dim), dtype="float32")

            return (out / norms).astype("float32")



        try:

            if not processed:

                return np.zeros((0, self.emb_dim), dtype="float32")



            global _QUERY_EMB_CACHE

            if cache_enabled and _QUERY_EMB_CACHE is None and cache_max > 0 and cache_ttl > 0:

                _QUERY_EMB_CACHE = _TtlLruCache(maxsize=max(16, cache_max), ttl_s=max(30, cache_ttl))



            cached_vectors: list[Optional[np.ndarray]] = [None] * len(processed)

            miss_prompts: list[str] = []

            miss_indices: list[int] = []

            hits = 0

            miss = 0

            if cache_enabled and _QUERY_EMB_CACHE is not None and cache_max > 0 and cache_ttl > 0:

                for idx, prompt in enumerate(processed):

                    raw = raw_for_cache[idx] if idx < len(raw_for_cache) else ""

                    if cache_max_chars > 0 and len(raw) > cache_max_chars:

                        miss += 1

                        miss_prompts.append(prompt)

                        miss_indices.append(idx)

                        continue

                    key = _QUERY_EMB_CACHE.make_key(self.llama_emb_model, self.llama_emb_endpoint, prompt)

                    vec = _QUERY_EMB_CACHE.get(key)

                    if vec is not None:

                        hits += 1

                        cached_vectors[idx] = vec

                    else:

                        miss += 1

                        miss_prompts.append(prompt)

                        miss_indices.append(idx)

                if cache_log and (hits or miss):

                    print(f"[rag_cache] query_emb hit={1 if hits else 0} hits={hits} miss={miss}")

            else:

                miss_prompts = processed[:]

                miss_indices = list(range(len(processed)))



            out_all = np.zeros((len(processed), self.emb_dim), dtype="float32")

            if miss_prompts:

                miss_out = _embed_processed(miss_prompts)

                if miss_out.size == 0 or miss_out.shape[0] != len(miss_prompts):

                    return np.zeros((0, self.emb_dim), dtype="float32")

                for j, idx in enumerate(miss_indices):

                    out_all[idx] = miss_out[j]

                    if cache_enabled and _QUERY_EMB_CACHE is not None and cache_max > 0 and cache_ttl > 0:

                        raw = raw_for_cache[idx] if idx < len(raw_for_cache) else ""

                        if (cache_max_chars <= 0) or (len(raw) <= cache_max_chars):

                            key = _QUERY_EMB_CACHE.make_key(self.llama_emb_model, self.llama_emb_endpoint, processed[idx])

                            _QUERY_EMB_CACHE.set(key, miss_out[j])



            for idx, vec in enumerate(cached_vectors):

                if vec is None:

                    continue

                out_all[idx] = vec



            norms = np.linalg.norm(out_all, axis=1)

            if np.any(norms == 0):

                return np.zeros((0, self.emb_dim), dtype="float32")

            return out_all.astype("float32")

        except Exception as e:

            print(f"[Retriever] embed failed (llama), skip embeddings. err={e}")

            return np.zeros((0, self.emb_dim), dtype="float32")





    def _embed_with_llama(self, texts: List[str]) -> np.ndarray:

        if not texts:

            return np.zeros((0, self.emb_dim), dtype="float32")

        self.last_emb_error = None

        try:

            client_batch = int(os.getenv("EMB_CLIENT_BATCH_TEXTS", "1"))

        except Exception:

            client_batch = 1

        if client_batch > 0 and len(texts) > client_batch:

            batches: List[np.ndarray] = []

            for i in range(0, len(texts), client_batch):

                chunk = texts[i : i + client_batch]

                arr = self._embed_with_llama(chunk)

                if arr.size == 0 or arr.shape[0] != len(chunk):

                    return np.zeros((0, self.emb_dim), dtype="float32")

                batches.append(arr)

            return np.vstack(batches) if batches else np.zeros((0, self.emb_dim), dtype="float32")

        if self.emb_priority == "background" and _emb_in_cooldown is not None and _emb_in_cooldown():

            self.last_emb_error = {"kind": "not_ready", "reason": "watchdog_cooldown"}

            if os.getenv("EMB_LOG_SKIP", "false").lower() in {"1", "true", "yes", "on"}:

                print("[Retriever] embed skipped: watchdog cooldown")

            return np.zeros((0, self.emb_dim), dtype="float32")

        if not _wait_for_resources():

            print("[Retriever] Embedding skipped due to high CPU/GPU usage.")

            if EMB_RESOURCE_ACTION == "proceed":

                print("[Retriever] Proceeding with embedding despite high usage.")

            else:

                self.last_emb_error = {"kind": "not_ready", "reason": "resource_guard"}

                return np.zeros((0, self.emb_dim), dtype="float32")

        payload = {"model": self.llama_emb_model, "input": texts}

        if os.getenv("EMB_LOG_PAYLOAD", "false").lower() in {"1", "true", "yes", "on"}:

            max_chars = max((len(t or "") for t in texts), default=0)

            max_tokens = 0

            try:

                for t in texts[:3]:

                    tok = tokenize_count(t or "", self.llama_emb_endpoint, model=self.llama_emb_model) or 0

                    max_tokens = max(max_tokens, int(tok))

            except Exception:

                pass

            preview = [{"chars": len(t or ""), "head": (t or "")[:80]} for t in texts[:2]]

            print(

                "[Retriever] embed payload url=%s model=%s inputs=%d max_chars=%d max_tokens=%d preview=%s",

                f"{self.llama_emb_endpoint}/embeddings",

                self.llama_emb_model,

                len(texts),

                max_chars,

                max_tokens,

                json.dumps(preview, ensure_ascii=False),

            )

        if EMB_SLOTS_ENABLED:

            try:

                from src.utils.llm_guard import EMB_BG_QUEUE_TIMEOUT, EMB_QUEUE_TIMEOUT

                wait_s = EMB_BG_QUEUE_TIMEOUT if self.emb_priority == "background" else EMB_QUEUE_TIMEOUT

            except Exception:

                wait_s = 0.2 if self.emb_priority == "background" else 30.0

            ok_slots = wait_for_free_slot(

                self.llama_emb_endpoint,

                priority=self.emb_priority,

                timeout_s=float(wait_s or 0.0),

            )

            if not ok_slots:

                self.last_emb_error = {"kind": "not_ready", "reason": "slots_unavailable"}

                if os.getenv("EMB_LOG_SKIP", "false").lower() in {"1", "true", "yes", "on"}:

                    print("[Retriever] embed skipped: slots unavailable")

                return np.zeros((0, self.emb_dim), dtype="float32")

        with emb_guard(priority=self.emb_priority) as ok:

            if not ok:

                self.last_emb_error = {"kind": "not_ready", "reason": "emb_guard_busy"}

                if os.getenv("EMB_LOG_SKIP", "false").lower() in {"1", "true", "yes", "on"}:

                    print("[Retriever] embed skipped: emb_guard busy")

                return np.zeros((0, self.emb_dim), dtype="float32")

            last_err: Exception | None = None
            max_retries = int(os.getenv("EDGE_AGENT_EMB_HTTP_RETRIES", "6") or 6)
            retry_delay = float(os.getenv("EDGE_AGENT_EMB_HTTP_RETRY_DELAY", "2.0") or 2.0)
            for attempt in range(max(1, max_retries)):
                try:
                    lock_timeout = float(os.getenv("EDGE_AGENT_EMB_LOCK_TIMEOUT", "15") or 15)
                    with emb_global_lock(timeout_s=lock_timeout) as locked:
                        if not locked:
                            self.last_emb_error = {"kind": "not_ready", "reason": "emb_lock_busy"}
                            return np.zeros((0, self.emb_dim), dtype="float32")
                        resp = requests.post(
                            f"{self.llama_emb_endpoint}/embeddings", json=payload, timeout=120
                        )
                    if getattr(resp, "status_code", 0) >= 400:
                        try:
                            snippet = (resp.text or "")[:2000]
                        except Exception:

                            snippet = ""

                        if snippet:

                            print(f"[Retriever] embed http {resp.status_code} url={self.llama_emb_endpoint}/embeddings: {snippet}")

                        if os.getenv("EMB_LOG_ERROR_PAYLOAD", "false").lower() in {"1", "true", "yes", "on"}:

                            try:

                                payload_preview = json.dumps(payload, ensure_ascii=False)[:200]

                            except Exception:

                                payload_preview = ""

                            if payload_preview:

                                print(f"[Retriever] embed payload preview: {payload_preview}")

                        if getattr(resp, "status_code", 0) >= 500:

                            self.last_emb_error = {"kind": "server_error", "reason": f"http_{resp.status_code}"}

                        else:

                            self.last_emb_error = {"kind": "bad_request", "reason": f"http_{resp.status_code}"}

                    try:

                        if getattr(resp, "status_code", 0) >= 500 and _record_emb_failure is not None:

                            _record_emb_failure(f"emb_http_{resp.status_code}")

                    except Exception:

                        pass

                    resp.raise_for_status()

                    data = resp.json() if resp is not None else {}

                    items: list[Any] = []
                    if isinstance(data, dict):
                        items = data.get("data") or []
                    elif isinstance(data, list):
                        items = data

                    if not items:

                        return np.zeros((0, self.emb_dim), dtype="float32")

                    def _normalize_vec(raw: Any) -> Any:
                        if isinstance(raw, list) and raw and isinstance(raw[0], list):
                            flat: list[float] = []
                            for sub in raw:
                                if isinstance(sub, list):
                                    flat.extend(sub)
                                else:
                                    flat.append(sub)
                            return flat
                        return raw

                    arr: np.ndarray
                    if isinstance(items[0], list):
                        vectors = [np.asarray(_normalize_vec(v), dtype="float32") for v in items]
                        if len(vectors) != len(texts):
                            raise RuntimeError("llama-server embeddings response size mismatch")
                        arr = np.vstack(vectors)
                    elif isinstance(items[0], dict):
                        vectors = [None] * len(texts)
                        fallback_index = 0
                        for item in items:
                            if not isinstance(item, dict):
                                continue
                            idx = item.get("index")
                            vec = item.get("embedding")
                            if vec is None:
                                continue
                            vec = _normalize_vec(vec)
                            if idx is None:
                                if fallback_index >= len(vectors):
                                    continue
                                idx = fallback_index
                                fallback_index += 1
                            if 0 <= idx < len(vectors):
                                vectors[idx] = np.asarray(vec, dtype="float32")
                        if any(v is None for v in vectors):

                            raise RuntimeError("llama-server embeddings response missing embedding(s)")

                        arr = np.vstack([v for v in vectors if v is not None])
                    else:
                        return np.zeros((0, self.emb_dim), dtype="float32")
                    if arr.size == 0:

                        return np.zeros((0, self.emb_dim), dtype="float32")

                    # 归一化方式与 sentence-transformers 类似
                    norms = np.linalg.norm(arr, axis=1, keepdims=True)

                    if np.any(norms == 0):

                        raise RuntimeError("llama-server returned zero embedding")

                    return (arr / norms).astype("float32")

                except requests.exceptions.RequestException as exc:
                    try:
                        if _record_emb_failure is not None:
                            _record_emb_failure(type(exc).__name__)
                    except Exception:
                        pass
                    self.last_emb_error = {"kind": "exception", "reason": type(exc).__name__, "detail": str(exc)}
                    last_err = exc
                    if attempt + 1 < max_retries:
                        time.sleep(max(0.5, retry_delay * (attempt + 1)))
                        continue
                    raise
            if last_err is not None:

                raise last_err



    @staticmethod

    def _to_document(hit: dict) -> Document:

        """
        将 LanceDB 返回的行转换为 LangChain Document。
        """

        meta = {

            "source": hit.get("source", ""),

            "doc_id": hit.get("doc_id", ""),

            "source_type": hit.get("source_type", ""),

            "tags": hit.get("tags", ""),

            "created_at": hit.get("created_at", ""),

            "title": hit.get("title", ""),

            "pos": hit.get("pos", 0),

            "chunk_hash": hit.get("chunk_hash", ""),

            "score": hit.get("score", hit.get("_distance", 0.0)),

        }

        return Document(page_content=hit.get("text", ""), metadata=meta)





# ================= 全局单例助手 =================



_retriever: Retriever | None = None
_retriever_rev: int | None = None




def get_retriever() -> Retriever:
    """
    懒加载全局 Retriever，避免重复加载模型与索引表。
    """
    global _retriever
    global _retriever_rev
    rev = 0
    try:
        from src.db.chat_logger import get_kv_int

        rev = get_kv_int("rag_rev", default=0)
    except Exception:
        rev = 0
    if _retriever is None:
        _retriever = Retriever(index_dir=DEFAULT_VECTOR_URI)
        _retriever_rev = rev
    elif _retriever_rev is None or rev != _retriever_rev:
        try:
            _retriever = Retriever(index_dir=DEFAULT_VECTOR_URI)
            _retriever_rev = rev
            print(f"[Retriever] refreshed (rag_rev={rev})")
        except Exception as exc:
            print(f"[Retriever] refresh failed: {exc}")
    return _retriever




def set_retriever(new_retriever: Retriever) -> None:

    """
    替换全局 Retriever（例如重建索引后注入新实例）。
    """

    global _retriever

    _retriever = new_retriever



