"""
Task 9 — Retrieval Pipeline Hoan Chinh.

Ket hop semantic search + lexical search + reranking + PageIndex fallback
thanh mot pipeline thong nhat.

Logic:
    1. Chay semantic_search + lexical_search song song
    2. Merge ket qua bang RRF (Reciprocal Rank Fusion)
    3. Rerank bang RRF
    4. Neu top result score < threshold → fallback sang PageIndex
    5. Return top_k results

Ly do dung RRF de merge:
    - Hybrid search (dense + sparse) ket hop duoc diem manh cua ca 2:
        Semantic: hieu nghia, tim duoc dong nghia
        Lexical:  chinh xac voi tu khoa phap ly cu the (Dieu 248, NĐ-CP...)
    - RRF don gian, hieu qua, khong can normalize score giua 2 he thong khac nhau
    - Fallback PageIndex giup xu ly cac query ma hybrid khong tim duoc ket qua phu hop
"""

import sys
from pathlib import Path

# Add project root to path for absolute imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.task5_semantic_search import semantic_search
from src.task6_lexical_search import lexical_search
from src.task7_reranking import rerank_rrf


# =============================================================================
# CONFIGURATION
# =============================================================================

# Nguong score toi thieu: neu tat ca ket qua co score thap → fallback PageIndex
# RRF score voi k=60 thuong nam trong [0.008, 0.033] cho top results
# Dat 0.005 de chi fallback khi thuc su khong co ket qua nao phu hop
SCORE_THRESHOLD = 0.005

DEFAULT_TOP_K = 5

# So candidates lay tu moi ranker truoc khi merge (gap doi top_k de co buffer)
CANDIDATE_MULTIPLIER = 2


# =============================================================================
# RETRIEVAL PIPELINE
# =============================================================================

def retrieve(
    query: str,
    top_k: int = DEFAULT_TOP_K,
    score_threshold: float = SCORE_THRESHOLD,
    use_reranking: bool = True,
) -> list[dict]:
    """
    Retrieval pipeline hoan chinh voi hybrid search + fallback logic.

    Pipeline:
        Query
          |
          +-> Semantic Search (Task 5) -> dense_results  [top_k*2 results]
          |
          +-> Lexical Search  (Task 6) -> sparse_results [top_k*2 results]
          |
          +-> Merge bang RRF (Task 7)  -> merged_results [top_k*2 results]
          |     (doc xuat hien o ca 2 ranker → diem RRF cao hon)
          |
          +-> Lay top_k sau RRF        -> final_results
          |
          +-> Kiem tra score threshold
                |
                +-- Score >= threshold: return final_results
                |
                +-- Score < threshold → Fallback PageIndex (Task 8)
                      → return pageindex_results

    Args:
        query: Cau truy van tu nhien (tieng Viet hoac tieng Anh)
        top_k: So ket qua cuoi cung can tra ve
        score_threshold: Nguong RRF score toi thieu.
                        Neu best_score < threshold → fallback PageIndex.
        use_reranking: Co ap dung reranking (RRF merge) khong.
                      Neu False, chi dung semantic search.

    Returns:
        List of {
            'content': str,        # Noi dung chunk
            'score': float,        # Score (RRF hoac pageindex score)
            'metadata': dict,      # source, type, chunk_index
            'source': str          # 'hybrid' hoac 'pageindex'
        }
        Sorted by score descending, toi da top_k items.
    """
    candidate_k = top_k * CANDIDATE_MULTIPLIER

    # ==========================================================================
    # STEP 1: Chay Semantic Search (Task 5 — dense retrieval)
    # ==========================================================================
    try:
        dense_results = semantic_search(query, top_k=candidate_k)
    except Exception as e:
        print(f"[WARN] Semantic search loi: {e}")
        dense_results = []

    # ==========================================================================
    # STEP 2: Chay Lexical Search (Task 6 — BM25 sparse retrieval)
    # ==========================================================================
    try:
        sparse_results = lexical_search(query, top_k=candidate_k)
    except Exception as e:
        print(f"[WARN] Lexical search loi: {e}")
        sparse_results = []

    # ==========================================================================
    # STEP 3: Merge bang RRF (Task 7)
    # ==========================================================================
    if use_reranking and (dense_results or sparse_results):
        ranked_lists = []
        if dense_results:
            ranked_lists.append(dense_results)
        if sparse_results:
            ranked_lists.append(sparse_results)

        merged = rerank_rrf(ranked_lists, top_k=candidate_k, k=60)
    else:
        # Fallback: chi dung semantic results neu khong dung reranking
        merged = dense_results[:candidate_k]

    # ==========================================================================
    # STEP 4: Tag source = 'hybrid' va lay top_k
    # ==========================================================================
    final_results = []
    for item in merged[:top_k]:
        item_copy = item.copy()
        item_copy["source"] = "hybrid"
        final_results.append(item_copy)

    # ==========================================================================
    # STEP 5: Kiem tra threshold → fallback PageIndex neu can
    # ==========================================================================
    best_score = final_results[0]["score"] if final_results else 0.0

    if best_score < score_threshold:
        print(
            f"[INFO] Hybrid best_score={best_score:.6f} < threshold={score_threshold}. "
            f"Fallback sang PageIndex..."
        )
        try:
            from src.task8_pageindex_vectorless import pageindex_search
            fallback_results = pageindex_search(query, top_k=top_k)
            if fallback_results:
                return fallback_results[:top_k]
        except Exception as e:
            print(f"[WARN] PageIndex fallback loi: {e}. Tra ve hybrid results.")

    return final_results


# =============================================================================
# MAIN — Demo
# =============================================================================

if __name__ == "__main__":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

    print("=" * 65)
    print("Task 9: Retrieval Pipeline (Hybrid Search + Fallback)")
    print("=" * 65)

    test_queries = [
        "hinh phat cho toi tang tru trai phep chat ma tuy",
        "nghe si Viet Nam bi bat vi su dung ma tuy",
        "luat phong chong ma tuy 2021 quy dinh gi ve cai nghien",
    ]

    for query in test_queries:
        print(f"\n[QUERY] {query}")
        print("-" * 55)
        results = retrieve(query, top_k=3)
        if not results:
            print("  Khong co ket qua.")
        for i, r in enumerate(results, 1):
            source = r["metadata"].get("source", "?")
            retrieval_type = r.get("source", "?")
            score = r["score"]
            snippet = r["content"][:100].replace("\n", " ")
            print(f"  {i}. [score={score:.6f}] [{retrieval_type}] [{source}]")
            print(f"     {snippet}...")

    print("\n" + "=" * 65)
    print("[OK] Demo hoan thanh.")
