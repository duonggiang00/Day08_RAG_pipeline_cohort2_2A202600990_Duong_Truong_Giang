"""
Task 7 — Reranking Module.

Chọn 1 trong các phương pháp:
    - Cross-encoder reranker: Jina Reranker v2 (multilingual) hoặc Qwen3-Reranker
    - MMR (Maximal Marginal Relevance): tu implement
    - RRF (Reciprocal Rank Fusion): tu implement

Lựa chọn implement:
    DEFAULT = RRF (Reciprocal Rank Fusion)

    Lý do chọn RRF:
        - Không cần model AI hay API key bên ngoài -> chạy offline hoàn toàn.
        - Đã được chứng minh hiệu quả ngang hoặc hơn cross-encoder trong nhiều
          benchmark thực tế (Cormack et al., 2009).
        - Thiết kế tự nhiên cho hybrid search: gộp rank từ semantic + lexical.
        - Cực kỳ nhanh: O(n) không có inference.
        - Hằng số k=60 được khuyến nghị từ paper gốc, cân bằng tốt giữa
          các kết quả đứng đầu và các kết quả đứng sau.

    Bonus: MMR cũng được implement sẵn để demo diversity.

RRF Formula:
    RRF(doc) = sum(1 / (k + rank_r(doc))) for each ranker r
    -> doc xuất hiện ở vị trí cao trong nhiều ranker -> điểm cao nhất

MMR Formula:
    MMR = lambda * sim(query, doc) - (1-lambda) * max(sim(doc, selected))
    -> chọn doc vừa liên quan vừa khác nhau
"""

import sys
import io
from typing import Optional


# =============================================================================
# PHƯƠNG PHÁP 1: RRF — Reciprocal Rank Fusion (MẶC ĐỊNH)
# =============================================================================

def rerank_rrf(
    ranked_lists: list[list[dict]], top_k: int = 5, k: int = 60
) -> list[dict]:
    """
    Reciprocal Rank Fusion — gộp kết quả từ nhiều ranker.

    RRF(d) = Sum_r  1 / (k + rank_r(d))

    Ý nghĩa:
        - Với mỗi ranker (semantic, lexical...), một document ở vị trí rank r
          đóng góp 1/(k+r) vào tổng điểm RRF.
        - Document xuất hiện đứng đầu ở nhiều ranker -> điểm RRF cao nhất.
        - k=60: hằng số làm mượt, giảm ảnh hưởng của rank 1 so với rank 5
          (paper Cormack et al. 2009 khuyến nghị k=60).

    Args:
        ranked_lists: List of ranked result lists.
                      Mỗi list là output từ 1 ranker (semantic / lexical / ...).
                      Mỗi item: {'content': str, 'score': float, 'metadata': dict}
        top_k: Số lượng kết quả cuối cùng cần trả về.
        k: Smoothing constant (default=60, từ paper gốc).

    Returns:
        List of top_k candidates sorted by RRF score descending.
        Mỗi item có 'score' là RRF score thay cho score gốc.
    """
    rrf_scores: dict[str, float] = {}   # content -> RRF score tổng hợp
    content_map: dict[str, dict] = {}   # content -> full dict item

    for ranked_list in ranked_lists:
        for rank, item in enumerate(ranked_list, start=1):
            key = item["content"]  # Dùng content làm key để dedup
            rrf_scores[key] = rrf_scores.get(key, 0.0) + 1.0 / (k + rank)
            content_map[key] = item  # Giữ metadata từ item mới nhất

    # Sort theo RRF score descending
    sorted_items = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)

    results = []
    for content, score in sorted_items[:top_k]:
        item = content_map[content].copy()
        item["score"] = round(score, 8)
        results.append(item)

    return results


# =============================================================================
# PHƯƠNG PHÁP 2: MMR — Maximal Marginal Relevance
# =============================================================================

def _cosine_sim(v1: list[float], v2: list[float]) -> float:
    """Tính cosine similarity giữa 2 vector."""
    import math
    dot = sum(a * b for a, b in zip(v1, v2))
    norm1 = math.sqrt(sum(a * a for a in v1))
    norm2 = math.sqrt(sum(b * b for b in v2))
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return dot / (norm1 * norm2)


def rerank_mmr(
    query_embedding: list[float],
    candidates: list[dict],
    top_k: int = 5,
    lambda_param: float = 0.7,
) -> list[dict]:
    """
    Maximal Marginal Relevance — chon candidates vua relevant vua diverse.

    MMR = lambda * sim(query, doc) - (1-lambda) * max(sim(doc, selected_docs))

    Ý nghĩa:
        - lambda cao (gần 1.0): ưu tiên relevance -> giống semantic search thông thường.
        - lambda thấp (gần 0.0): ưu tiên diversity -> tránh trả về chunks giống nhau.
        - lambda=0.7: cân bằng, 70% relevance + 30% diversity.

    Args:
        query_embedding: Vector embedding của query (list[float], 384 dim với MiniLM).
        candidates: List of {'content': str, 'score': float, 'embedding': list, 'metadata': dict}
                    Lưu ý: mỗi candidate PHẢI có trường 'embedding'.
        top_k: Số lượng kết quả.
        lambda_param: Trade-off giữa relevance (1.0) và diversity (0.0).

    Returns:
        List of top_k candidates selected by MMR, sorted by MMR score descending.
    """
    if not candidates:
        return []

    selected_indices = []
    remaining = list(range(len(candidates)))

    for _ in range(min(top_k, len(candidates))):
        best_idx = None
        best_score = float("-inf")

        for idx in remaining:
            cand = candidates[idx]
            cand_emb = cand.get("embedding", [])
            if not cand_emb:
                continue

            # Relevance: cosine similarity với query
            relevance = _cosine_sim(query_embedding, cand_emb)

            # Redundancy: max similarity với các doc đã chọn
            if selected_indices:
                max_sim_to_selected = max(
                    _cosine_sim(cand_emb, candidates[s].get("embedding", []))
                    for s in selected_indices
                )
            else:
                max_sim_to_selected = 0.0

            # MMR score
            mmr_score = lambda_param * relevance - (1 - lambda_param) * max_sim_to_selected

            if mmr_score > best_score:
                best_score = mmr_score
                best_idx = idx

        if best_idx is None:
            break

        selected_indices.append(best_idx)
        remaining.remove(best_idx)

    results = []
    for idx in selected_indices:
        item = candidates[idx].copy()
        item.pop("embedding", None)  # Không trả về embedding trong output
        item["score"] = round(
            _cosine_sim(query_embedding, candidates[idx].get("embedding", [])), 6
        )
        results.append(item)

    return results


# =============================================================================
# PHƯƠNG PHÁP 3: Cross-Encoder (stub — cần API key)
# =============================================================================

def rerank_cross_encoder(
    query: str, candidates: list[dict], top_k: int = 5
) -> list[dict]:
    """
    Rerank candidates su dung cross-encoder model.

    Cross-encoder khác bi-encoder (Task 5):
        - Bi-encoder: embed query va doc RIENG -> cosine similarity (nhanh)
        - Cross-encoder: doc query va doc CUNG 1 luc -> attention giua 2 -> chinh xac hon nhieu

    Options:
        A) Jina Reranker API (can JINA_API_KEY):
           POST https://api.jina.ai/v1/rerank
        B) Local model: cross-encoder/ms-marco-MiniLM-L-6-v2 (nhe)
        C) Local model: jinaai/jina-reranker-v2-base-multilingual (tot cho tieng Viet)

    Hien tai: STUB - fallback ve RRF neu khong co API key.
    De dung that: them JINA_API_KEY vao .env va uncomment code ben duoi.
    """
    import os

    jina_api_key = os.environ.get("JINA_API_KEY", "")

    if jina_api_key:
        # Option A: Jina Reranker API
        import requests
        response = requests.post(
            "https://api.jina.ai/v1/rerank",
            headers={"Authorization": f"Bearer {jina_api_key}"},
            json={
                "model": "jina-reranker-v2-base-multilingual",
                "query": query,
                "documents": [c["content"] for c in candidates],
                "top_n": top_k
            }
        )
        reranked = response.json()["results"]
        return [
            {**candidates[r["index"]], "score": round(r["relevance_score"], 6)}
            for r in reranked
        ]
    else:
        # Fallback: dung RRF voi single list khi khong co API key
        print("[WARN] JINA_API_KEY chua duoc dat. Fallback ve RRF.")
        return rerank_rrf([candidates], top_k=top_k)


# =============================================================================
# UNIFIED INTERFACE — Ham chinh
# =============================================================================

def rerank(
    query: str,
    candidates: list[dict],
    top_k: int = 5,
    method: str = "rrf",  # "rrf" | "mmr" | "cross_encoder"
) -> list[dict]:
    """
    Unified reranking interface.

    Goi ham nay tu Task 9 (Retrieval Pipeline).

    Args:
        query: Cau truy van goc
        candidates: Danh sach candidates tu retrieval (semantic + lexical)
        top_k: So ket qua sau rerank
        method: Phuong phap reranking
                - "rrf"           : Reciprocal Rank Fusion (mac dinh, khong can model)
                - "mmr"           : Maximal Marginal Relevance (can embedding)
                - "cross_encoder" : Cross-encoder model / Jina API

    Returns:
        List of top_k reranked candidates, sorted by score descending.
        Moi item: {'content': str, 'score': float, 'metadata': dict}
    """
    if not candidates:
        return []

    if method == "rrf":
        # RRF: xu ly candidates nhu 1 ranked list duy nhat
        # (thong thuong goi rerank_rrf([semantic_results, lexical_results]) truc tiep tu Task 9)
        return rerank_rrf([candidates], top_k=top_k)

    elif method == "mmr":
        # MMR: can embedding trong candidates
        # Candidates phai co truong 'embedding' (list[float])
        if not candidates[0].get("embedding"):
            raise ValueError(
                "MMR reranking yeu cau candidates co truong 'embedding'. "
                "Embed query va candidates truoc khi goi rerank_mmr()."
            )
        from src.task5_semantic_search import _embed_query
        query_emb = _embed_query(query)
        return rerank_mmr(query_emb, candidates, top_k=top_k)

    elif method == "cross_encoder":
        return rerank_cross_encoder(query, candidates, top_k)

    else:
        raise ValueError(f"Unknown rerank method: {method}. Chon: rrf | mmr | cross_encoder")


# =============================================================================
# MAIN — Demo / Test thu cong
# =============================================================================

if __name__ == "__main__":
    # Fix encoding chi khi chay truc tiep (tranh xung dot voi pytest capture)
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    print("=" * 60)
    print("Task 7: Reranking Demo (RRF)")
    print("=" * 60)

    # Gia su semantic search tra ve:
    semantic_results = [
        {"content": "Dieu 248: Toi tang tru trai phep chat ma tuy", "score": 0.85, "metadata": {"source": "73luat.md"}},
        {"content": "Nghe si Huu Tin lanh an 7 nam 6 thang tu", "score": 0.80, "metadata": {"source": "article_05.md"}},
        {"content": "Hinh phat tu 2-7 nam cho toi tang tru", "score": 0.72, "metadata": {"source": "151-168-chuongXX.md"}},
        {"content": "Phong, chong ma tuy la nhiem vu cua toan xa hoi", "score": 0.60, "metadata": {"source": "73luat.md"}},
    ]

    # Gia su lexical search (BM25) tra ve:
    lexical_results = [
        {"content": "Nghe si Huu Tin lanh an 7 nam 6 thang tu", "score": 5.2, "metadata": {"source": "article_05.md"}},
        {"content": "Dieu 248: Toi tang tru trai phep chat ma tuy", "score": 4.8, "metadata": {"source": "73luat.md"}},
        {"content": "Xu phat hanh chinh doi voi nguoi su dung ma tuy", "score": 3.1, "metadata": {"source": "105.signed_02.md"}},
    ]

    print("\n[METHOD] RRF - Reciprocal Rank Fusion (gop 2 ranked lists)")
    print("-" * 40)
    rrf_results = rerank_rrf([semantic_results, lexical_results], top_k=3, k=60)
    for i, r in enumerate(rrf_results, 1):
        source = r["metadata"].get("source", "?")
        print(f"  {i}. [RRF score={r['score']:.6f}] [{source}]")
        print(f"     {r['content'][:80]}...")

    print("\n[METHOD] rerank() unified interface (method='rrf')")
    print("-" * 40)
    combined = semantic_results + lexical_results  # gom lai truoc
    unified_results = rerank("hinh phat tang tru ma tuy", combined, top_k=3)
    for i, r in enumerate(unified_results, 1):
        print(f"  {i}. [score={r['score']:.6f}] {r['content'][:80]}...")

    print("\n" + "=" * 60)
    print("[OK] Demo hoan thanh.")
