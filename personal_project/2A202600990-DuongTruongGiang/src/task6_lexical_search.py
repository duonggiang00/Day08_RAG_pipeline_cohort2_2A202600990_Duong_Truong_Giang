"""
Task 6 — Lexical Search Module (BM25).

Mặc định sử dụng BM25. Nếu dùng phương pháp khác (TF-IDF, Elasticsearch,
Weaviate BM25 built-in), hãy giải thích cơ chế trong buổi demo -> +5 bonus.

Cài đặt:
    pip install rank-bm25

BM25 hoạt động thế nào:
    - Term Frequency (TF): từ xuất hiện nhiều trong document -> điểm cao
    - Inverse Document Frequency (IDF): từ hiếm -> quan trọng hơn
    - Document length normalization: document dài không bị ưu tiên quá mức
    - Formula: score(q,d) = Sum IDF(qi) * (tf(qi,d) * (k1+1)) / (tf(qi,d) + k1*(1-b+b*|d|/avgdl))
    - k1=1.5 (term saturation), b=0.75 (length normalization)

Lý do chọn BM25 (BM25Okapi):
    - Đây là tiêu chuẩn công nghiệp cho lexical search, được dùng trong Elasticsearch,
      Weaviate, OpenSearch và nhiều hệ thống tìm kiếm lớn.
    - Tốt hơn TF-IDF thuần vì có document length normalization -> tránh ưu tiên
      các chunk dài không hợp lý.
    - Đặc biệt hiệu quả khi query có từ khóa pháp lý cụ thể như "Điều 248",
      "NĐ-CP", số điều khoản... mà semantic search dễ bỏ qua.

Tokenization:
    - Dùng .lower().split() đơn giản (whitespace tokenizer).
    - Tiếng Việt thường có từ ghép (ma túy, phòng chống), split theo space
      vẫn hoạt động ổn cho BM25 trong bài toán này.
    - Nâng cao hơn có thể dùng underthesea.word_tokenize() cho tiếng Việt.

Corpus source:
    - Load trực tiếp từ ChromaDB (cùng data đã index ở Task 4).
    - Đảm bảo BM25 và semantic search hoạt động trên cùng tập dữ liệu,
      nhất quán cho hybrid search ở Task 9.
"""

import sys
import io
from pathlib import Path

# =============================================================================
# CONFIGURATION
# =============================================================================

CHROMA_DB_PATH = Path(__file__).parent.parent / "data" / "chroma"
COLLECTION_NAME = "DrugLawDocs"

# Cache toàn cục để tránh load lại nhiều lần trong cùng một session
_CORPUS: list[dict] = []
_BM25_INDEX = None


# =============================================================================
# CORPUS LOADING
# =============================================================================

def _load_corpus_from_chroma() -> list[dict]:
    """
    Load toàn bộ chunks từ ChromaDB về RAM để build BM25 index.

    Lý do dùng ChromaDB thay vì đọc lại file markdown:
        - Đảm bảo cùng tập chunks, cùng metadata với Task 4 và Task 5.
        - Không cần re-chunk, tiết kiệm thời gian.

    Returns:
        List of {'content': str, 'metadata': {'source': str, 'type': str, 'chunk_index': int}}
    """
    import chromadb

    client = chromadb.PersistentClient(path=str(CHROMA_DB_PATH))
    collection = client.get_collection(name=COLLECTION_NAME)

    total = collection.count()
    if total == 0:
        raise RuntimeError(
            "ChromaDB collection rong. Hay chay Task 4 truoc de index du lieu."
        )

    # Lấy toàn bộ chunks (get với limit=total)
    result = collection.get(
        limit=total,
        include=["documents", "metadatas"]
    )

    corpus = []
    for doc, meta in zip(result["documents"], result["metadatas"]):
        corpus.append({
            "content": doc,
            "metadata": {
                "source": meta.get("source", ""),
                "type": meta.get("type", ""),
                "chunk_index": meta.get("chunk_index", -1),
            }
        })
    return corpus


# =============================================================================
# BM25 INDEX
# =============================================================================

def build_bm25_index(corpus: list[dict]):
    """
    Xây dựng BM25 index từ corpus.

    Tokenization: lowercase + split theo whitespace.
    Với tiếng Việt, split() hoạt động đủ tốt cho từ đơn;
    từ ghép (ma túy, phòng chống) sẽ bị tách thành 2 token
    nhưng BM25 vẫn match được nếu query cũng split tương tự.

    Args:
        corpus: List of {'content': str, 'metadata': dict}

    Returns:
        BM25Okapi object đã index xong
    """
    from rank_bm25 import BM25Okapi

    # Tokenize toàn bộ corpus: lowercase + split
    tokenized_corpus = [doc["content"].lower().split() for doc in corpus]
    bm25 = BM25Okapi(tokenized_corpus)
    return bm25


def _get_index():
    """
    Lazy-load: chỉ build index lần đầu, cache lại cho các lần sau.
    Giúp lexical_search() gọi nhiều lần không bị chậm.
    """
    global _CORPUS, _BM25_INDEX
    if _BM25_INDEX is None:
        _CORPUS = _load_corpus_from_chroma()
        _BM25_INDEX = build_bm25_index(_CORPUS)
    return _BM25_INDEX, _CORPUS


# =============================================================================
# LEXICAL SEARCH
# =============================================================================

def lexical_search(query: str, top_k: int = 10) -> list[dict]:
    """
    Tìm kiếm từ khóa sử dụng BM25 (Okapi BM25).

    Quy trình:
        1. Load corpus từ ChromaDB (lazy, chỉ load 1 lần)
        2. Build BM25 index từ corpus (lazy, chỉ build 1 lần)
        3. Tokenize query: query.lower().split()
        4. Tính BM25 score cho từng chunk trong corpus
        5. Sắp xếp descending, lọc score > 0, lấy top_k

    Args:
        query: Câu truy vấn (tiếng Việt hoặc tiếng Anh)
        top_k: Số lượng kết quả tối đa

    Returns:
        List of {
            'content': str,      # Nội dung chunk khớp
            'score': float,      # BM25 score (>0 = có match, 0 = không match)
            'metadata': dict     # source, type, chunk_index
        }
        Sorted by score descending (liên quan nhất đứng đầu).
        Chỉ trả về các chunk có score > 0 (có ít nhất 1 từ khớp).
    """
    import numpy as np

    # Bước 1 & 2: Lazy load corpus + BM25 index
    bm25, corpus = _get_index()

    # Bước 3: Tokenize query (cùng cách với corpus để nhất quán)
    tokenized_query = query.lower().split()

    # Bước 4: Tính BM25 score cho tất cả chunks
    scores = bm25.get_scores(tokenized_query)

    # Bước 5: Lấy top_k indices, sort descending
    top_indices = np.argsort(scores)[::-1][:top_k]

    results = []
    for idx in top_indices:
        score = float(scores[idx])
        if score <= 0:
            continue  # Bỏ qua chunk không có từ nào khớp
        results.append({
            "content": corpus[idx]["content"],
            "score": round(score, 6),
            "metadata": corpus[idx]["metadata"]
        })

    # Đảm bảo sort descending (argsort đã làm nhưng double-check)
    results.sort(key=lambda x: x["score"], reverse=True)
    return results


# =============================================================================
# MAIN — Demo / Test thủ công
# =============================================================================

if __name__ == "__main__":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    print("=" * 60)
    print("Task 6: Lexical Search (BM25) Demo")
    print(f"  Corpus source: ChromaDB @ {CHROMA_DB_PATH}")
    print("=" * 60)

    print("\n[INFO] Dang load corpus va build BM25 index...")
    try:
        bm25_idx, corpus = _get_index()
        print(f"[OK] Da index {len(corpus)} chunks vao BM25.")
    except RuntimeError as e:
        print(f"[ERROR] {e}")
        sys.exit(1)

    test_queries = [
        "Dieu 248 tang tru trai phep chat ma tuy",
        "nghe si Viet Nam bi bat vi ma tuy",
        "hinh phat phat tu",
    ]

    for query in test_queries:
        print(f"\n[QUERY] {query}")
        print("-" * 40)
        results = lexical_search(query, top_k=3)
        if not results:
            print("  Khong co ket qua nao co tu khop.")
        for i, r in enumerate(results, 1):
            source = r["metadata"].get("source", "unknown")
            score = r["score"]
            snippet = r["content"][:120].replace("\n", " ")
            print(f"  {i}. [score={score:.4f}] [{source}]")
            print(f"     {snippet}...")

    print("\n" + "=" * 60)
    print("[OK] Demo hoan thanh.")
