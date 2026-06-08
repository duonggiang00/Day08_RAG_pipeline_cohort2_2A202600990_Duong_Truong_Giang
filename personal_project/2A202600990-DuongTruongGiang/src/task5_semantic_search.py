"""
Task 5 — Semantic Search Module.

Viết module tìm kiếm ngữ nghĩa (dense retrieval) trên vector store.

Yêu cầu:
    - Input: query string + top_k
    - Output: danh sách chunks có score, sorted descending
    - Phải tương thích với embedding model và vector store ở Task 4

Lựa chọn kỹ thuật:
    - Embedding model: sentence-transformers/all-MiniLM-L6-v2 (384 dim)
      => Phải dùng cùng model với Task 4 để query vector và stored vectors
         cùng không gian ngữ nghĩa, đảm bảo cosine similarity có ý nghĩa.
    - Vector store: ChromaDB (persistent, path = data/chroma/)
    - Similarity metric: cosine distance (ChromaDB mặc định)
      => score = 1 - cosine_distance (khoảng [0, 1], càng cao càng liên quan)
"""

import sys
import io
from pathlib import Path

# =============================================================================
# CONFIGURATION — Phải khớp với Task 4
# =============================================================================

# Cùng embedding model với Task 4 để query vector nằm cùng không gian
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Cùng ChromaDB path và collection name với Task 4
CHROMA_DB_PATH = Path(__file__).parent.parent / "data" / "chroma"
COLLECTION_NAME = "DrugLawDocs"


# =============================================================================
# IMPLEMENTATION
# =============================================================================

def _get_chroma_collection():
    """Kết nối đến ChromaDB collection đã index ở Task 4."""
    import chromadb
    client = chromadb.PersistentClient(path=str(CHROMA_DB_PATH))
    collection = client.get_collection(name=COLLECTION_NAME)
    return collection


def _embed_query(query: str) -> list[float]:
    """
    Embed query string bằng cùng model đã dùng ở Task 4.

    Lý do: Query vector phải nằm cùng không gian vector với các chunk đã index.
    Nếu dùng model khác, cosine similarity sẽ không có ý nghĩa.
    """
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(EMBEDDING_MODEL)
    embedding = model.encode(query)
    return embedding.tolist()


def semantic_search(query: str, top_k: int = 10) -> list[dict]:
    """
    Tìm kiếm ngữ nghĩa sử dụng vector similarity (dense retrieval).

    Quy trình:
        1. Embed query bằng cùng model ở Task 4 (all-MiniLM-L6-v2)
        2. Query ChromaDB với cosine similarity
        3. Chuyển cosine distance → similarity score (1 - distance)
        4. Return top_k results sorted descending theo score

    Args:
        query: Câu truy vấn tự nhiên (tiếng Việt hoặc tiếng Anh)
        top_k: Số lượng kết quả tối đa cần trả về

    Returns:
        List of {
            'content': str,      # Nội dung chunk
            'score': float,      # Cosine similarity score (0 -> 1, cao hơn = liên quan hơn)
            'metadata': dict     # source, type, chunk_index
        }
        Sorted by score descending (liên quan nhất đứng đầu).

    Raises:
        RuntimeError: Nếu ChromaDB chưa có data (cần chạy Task 4 trước).
    """
    # Bước 1: Embed query bằng cùng model ở Task 4
    query_embedding = _embed_query(query)

    # Bước 2: Query ChromaDB với cosine similarity
    try:
        collection = _get_chroma_collection()
    except Exception as e:
        raise RuntimeError(
            f"Khong the ket noi ChromaDB tai {CHROMA_DB_PATH}. "
            f"Hay chay Task 4 truoc de index du lieu. Chi tiet: {e}"
        )

    # ChromaDB query với embedding vector
    # include=['documents', 'metadatas', 'distances'] để lấy đủ thông tin
    query_results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, collection.count()),  # Không query nhiều hơn số chunks có
        include=["documents", "metadatas", "distances"]
    )

    # Bước 3: Parse kết quả và tính similarity score
    results = []
    documents = query_results.get("documents", [[]])[0]
    metadatas = query_results.get("metadatas", [[]])[0]
    distances = query_results.get("distances", [[]])[0]

    for doc, meta, dist in zip(documents, metadatas, distances):
        # ChromaDB trả về cosine DISTANCE (0 = giống nhau, 2 = khác hoàn toàn)
        # Chuyển sang SIMILARITY score: 1 - distance/2 để normalize về [0, 1]
        # Với cosine distance trong ChromaDB: range là [0, 2] nên chia 2 để normalize
        similarity_score = 1.0 - (dist / 2.0)

        results.append({
            "content": doc,
            "score": round(similarity_score, 6),
            "metadata": {
                "source": meta.get("source", ""),
                "type": meta.get("type", ""),
                "chunk_index": meta.get("chunk_index", -1),
            }
        })

    # Bước 4: Sort descending theo score (ChromaDB thường đã sort nhưng đảm bảo chắc chắn)
    results.sort(key=lambda x: x["score"], reverse=True)

    return results


# =============================================================================
# MAIN — Demo / Test thủ công
# =============================================================================

if __name__ == "__main__":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    print("=" * 60)
    print("Task 5: Semantic Search Demo")
    print(f"  Embedding model: {EMBEDDING_MODEL}")
    print(f"  Vector store: ChromaDB @ {CHROMA_DB_PATH}")
    print("=" * 60)

    test_queries = [
        "hinh phat cho toi tang tru ma tuy",
        "nghe si Viet Nam lien quan ma tuy",
        "quy dinh phap luat ve chat cam",
    ]

    for query in test_queries:
        print(f"\n[QUERY] {query}")
        print("-" * 40)
        try:
            results = semantic_search(query, top_k=3)
            if not results:
                print("  Khong co ket qua nao.")
            for i, r in enumerate(results, 1):
                source = r["metadata"].get("source", "unknown")
                score = r["score"]
                snippet = r["content"][:120].replace("\n", " ")
                print(f"  {i}. [score={score:.4f}] [{source}]")
                print(f"     {snippet}...")
        except RuntimeError as e:
            print(f"  [ERROR] {e}")
            break

    print("\n" + "=" * 60)
    print("[OK] Demo hoan thanh.")
