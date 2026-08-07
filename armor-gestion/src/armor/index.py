"""Indexes: Postgres + pgvector (dense) and OpenSearch (BM25), versioned with an alias swap.

    uv run python -m armor.index build [--strategy naive table_aware]

Each build writes a table ``chunks_<strategy>__<version>`` and an OpenSearch index of the same
name, then points the stable names (a Postgres view and an OpenSearch alias ``chunks_<strategy>``)
at them. Queries only use the stable names, so a new embedding model is a new version built
next to the old one and switched in one step (protocol ``monitoring``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re

import numpy as np

from armor import chunk, contextual, corpus

PG_DSN = os.environ.get("ARMOR_PG_DSN", "postgresql://armor:armor@127.0.0.1:5544/armor")
OS_URL = os.environ.get("ARMOR_OS_URL", "http://127.0.0.1:9244")
EMBED_MODEL = "BAAI/bge-base-en-v1.5"
EMBED_DIM = 768
INDEX_VERSION = "bge-base-en-v1.5__ctx-qwen2.5-7b"
EMBEDDINGS = corpus.ROOT / "data" / "indexes" / "armor"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def physical_name(strategy: str, version: str = INDEX_VERSION) -> str:
    return f"chunks_{strategy}__{slug(version)}"


def stable_name(strategy: str) -> str:
    return f"chunks_{strategy}"


def embed(model, texts: list[str], tag: str) -> np.ndarray:
    """Normalized embeddings, cached on disk by a hash of the model and the exact texts."""
    digest = hashlib.sha256((EMBED_MODEL + "\x00" + "\x00".join(texts)).encode()).hexdigest()[:16]
    path = EMBEDDINGS / f"{tag}__{digest}.npy"
    if path.exists():
        return np.load(path)
    emb = model.encode(texts, batch_size=64, normalize_embeddings=True, convert_to_numpy=True)
    EMBEDDINGS.mkdir(parents=True, exist_ok=True)
    np.save(path, emb.astype(np.float32))
    return emb


def pg_connect():
    import psycopg
    from pgvector.psycopg import register_vector

    conn = psycopg.connect(PG_DSN, autocommit=True)
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    register_vector(conn)
    return conn


def os_client():
    from opensearchpy import OpenSearch

    return OpenSearch(OS_URL, timeout=120)


def build_postgres(conn, strategy: str, chunks: list[chunk.Chunk], texts, emb) -> None:
    table, view = physical_name(strategy), stable_name(strategy)
    conn.execute(f"DROP TABLE IF EXISTS {table} CASCADE")
    conn.execute(
        f"""CREATE TABLE {table} (
            pos integer PRIMARY KEY, id text UNIQUE, filing text, page integer, kind text,
            text text, indexed_text text, units jsonb, parent_table text,
            embedding vector({EMBED_DIM}))"""
    )
    with conn.cursor() as cur:
        with cur.copy(
            f"COPY {table} (pos, id, filing, page, kind, text, indexed_text, units, parent_table,"
            " embedding) FROM STDIN"
        ) as copy:
            for pos, (c, t, e) in enumerate(zip(chunks, texts, emb, strict=True)):
                copy.write_row(
                    (
                        pos,
                        c.id,
                        c.filing,
                        c.page,
                        c.kind,
                        c.text,
                        t,
                        json.dumps(c.units),
                        c.parent_table,
                        e,
                    )
                )
    conn.execute(f"CREATE INDEX ON {table} USING hnsw (embedding vector_ip_ops)")
    conn.execute(f"CREATE INDEX ON {table} (filing)")
    conn.execute(f"DROP VIEW IF EXISTS {view}")
    conn.execute(f"CREATE VIEW {view} AS SELECT * FROM {table}")


def build_opensearch(client, strategy: str, chunks: list[chunk.Chunk], texts) -> None:
    from opensearchpy import helpers

    index, alias = physical_name(strategy), stable_name(strategy)
    if client.indices.exists(index=index):
        client.indices.delete(index=index)
    client.indices.create(
        index=index,
        body={
            "settings": {"number_of_shards": 1, "number_of_replicas": 0},
            "mappings": {
                "properties": {
                    "pos": {"type": "integer"},
                    "filing": {"type": "keyword"},
                    "indexed_text": {"type": "text", "analyzer": "standard"},
                }
            },
        },
    )
    actions = (
        {"_index": index, "_id": str(pos), "pos": pos, "filing": c.filing, "indexed_text": t}
        for pos, (c, t) in enumerate(zip(chunks, texts, strict=True))
    )
    helpers.bulk(client, actions, chunk_size=1000, request_timeout=300)
    client.indices.refresh(index=index)
    old = (
        list(client.indices.get_alias(name=alias).keys())
        if client.indices.exists_alias(name=alias)
        else []
    )
    ops = [{"remove": {"index": i, "alias": alias}} for i in old if i != index]
    client.indices.update_aliases(
        body={"actions": ops + [{"add": {"index": index, "alias": alias}}]}
    )


def build(strategies) -> None:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(EMBED_MODEL, device="cuda")
    conn, client = pg_connect(), os_client()
    for strategy in strategies:
        chunks = chunk.load_chunks(strategy)
        contexts = contextual.load_contexts(strategy)
        missing = sum(c.id not in contexts for c in chunks)
        if missing:
            raise RuntimeError(f"{strategy}: {missing} chunks have no context yet")
        texts = [contextual.indexed_text(c, contexts) for c in chunks]
        emb = embed(model, texts, f"{strategy}__{slug(INDEX_VERSION)}")
        build_postgres(conn, strategy, chunks, texts, emb)
        build_opensearch(client, strategy, chunks, texts)
        print(f"{strategy}: {len(chunks)} chunks indexed as {physical_name(strategy)}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="armor.index")
    sub = parser.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--strategy", nargs="*", default=list(chunk.STRATEGIES))
    args = parser.parse_args()
    build(args.strategy)


if __name__ == "__main__":
    main()
