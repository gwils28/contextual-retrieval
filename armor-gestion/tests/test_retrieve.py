from armor import chunk, index, retrieve


def test_gold_positions_and_score():
    chunks = [
        chunk.Chunk("a", "X/2008", 1, "", "text", "", ["p:X:1:0"]),
        chunk.Chunk("b", "X/2008", 1, "", "table", "", ["t:X:0:0", "t:X:0:1"]),
        chunk.Chunk("c", "X/2008", 2, "", "table", "", ["t:X:0:0", "t:X:0:2"]),
    ]
    facts = [{"elements": ["p:X:1:0"]}, {"elements": ["t:X:0:2", "t:X:9:9"]}]
    gold = retrieve.gold_positions(facts, chunks)
    assert gold == [{0}, {2}]
    assert retrieve.score([2, 0, 1], gold, 2) == (1, 1.0)
    assert retrieve.score([2, 1, 0], gold, 2) == (0, 0.5)


def test_summarize_configs_and_latency():
    row = {
        "gold": [[1]],
        "dense": [1],
        "bm25": [0],
        "fused": [0, 1],
        "reranked": [1, 0],
        "seconds": {"dense": 0.1, "bm25": 0.2, "rerank": 0.5, "total": 0.8},
    }
    m = retrieve.summarize([row])
    assert m["dense"]["pass_all@5"] == 1.0 and m["bm25"]["pass_all@5"] == 0.0
    assert m["hybrid_rrf"]["latency_p50_s"] == 0.30000000000000004
    assert m["hybrid_rrf_rerank"]["latency_p95_s"] == 0.8


def test_query_and_index_names():
    assert retrieve.query_text("what?", "UNP/2012") == "Union Pacific Corporation: what?"
    assert index.physical_name("naive", "bge-base-en-v1.5__ctx-qwen2.5-7b") == (
        "chunks_naive__bge_base_en_v1_5_ctx_qwen2_5_7b"
    )
    assert index.stable_name("table_aware") == "chunks_table_aware"


def test_ci_gate_pass_all():
    import numpy as np
    from armor import ci_gate

    texts = ["revenue grew in 2008", "headcount fell", "net income 2008 rose"]
    emb = np.eye(3, dtype=np.float32)
    q_emb = np.array([[1, 0, 0], [0, 0, 1]], dtype=np.float32)
    value = ci_gate.pass_all_at_k(texts, emb, ["revenue", "net income"], q_emb, [[[0]], [[2]]], 1)
    assert value == 1.0
    assert ci_gate.pass_all_at_k(texts, emb, ["revenue"], q_emb[:1], [[[1]]], 1) == 0.0
