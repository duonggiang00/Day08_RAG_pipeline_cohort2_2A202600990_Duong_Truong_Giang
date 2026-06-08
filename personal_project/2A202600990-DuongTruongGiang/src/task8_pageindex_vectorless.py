"""
Task 8 — PageIndex Vectorless RAG.

Dang ky tai khoan tai: https://pageindex.ai/developer
SDK & sample code: https://github.com/VectifyAI/PageIndex

PageIndex cho phep RAG ma khong can vector store — su dung
structural understanding cua document thay vi embedding.

PageIndex khac Vector RAG o cho:
    - Khong can chunk, khong can embed
    - Build "Table of Contents" tree tu document
    - Dung LLM reasoning de navigate tree -> tim dung phan can thiet
    - Chinh xac hon voi tai lieu phap ly phuc tap (98.7% tren FinanceBench)

Cai dat:
    pip install pageindex

Huong dan:
    1. Dang ky account tai https://pageindex.ai/developer
    2. Copy API key (dang pi_xxx)
    3. Tao file .env voi: PAGEINDEX_API_KEY=pi_xxx
    4. Chay upload_documents() mot lan duy nhat
    5. Sau do goi pageindex_search() de query

Luu y:
    - submit_document() chi nhan file PDF (khong nhan markdown/text)
    - Retrieval la async: submit_query() -> lay retrieval_id -> get_retrieval()
    - Doc ID duoc luu vao data/pageindex_doc_ids.json de tai su dung
"""

import os
import json
import time
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

PAGEINDEX_API_KEY = os.getenv("PAGEINDEX_API_KEY", "")
STANDARDIZED_DIR = Path(__file__).parent.parent / "data" / "standardized"
LANDING_LEGAL_DIR = Path(__file__).parent.parent / "data" / "landing" / "legal"

# File luu tru doc_ids da upload de khoi upload lai
DOC_IDS_FILE = Path(__file__).parent.parent / "data" / "pageindex_doc_ids.json"


# =============================================================================
# HELPERS
# =============================================================================

def _get_client():
    """Khoi tao PageIndexClient. Raise neu chua co API key."""
    if not PAGEINDEX_API_KEY:
        raise RuntimeError(
            "PAGEINDEX_API_KEY chua duoc dat. "
            "Hay tao file .env voi: PAGEINDEX_API_KEY=pi_xxx\n"
            "Dang ky tai: https://pageindex.ai/developer"
        )
    from pageindex.client import PageIndexClient
    return PageIndexClient(api_key=PAGEINDEX_API_KEY)


def _load_doc_ids() -> dict:
    """Doc danh sach doc_id da upload tu file cache."""
    if DOC_IDS_FILE.exists():
        return json.loads(DOC_IDS_FILE.read_text(encoding="utf-8"))
    return {}


def _save_doc_ids(doc_ids: dict):
    """Luu doc_ids vao file cache."""
    DOC_IDS_FILE.parent.mkdir(parents=True, exist_ok=True)
    DOC_IDS_FILE.write_text(json.dumps(doc_ids, indent=2, ensure_ascii=False), encoding="utf-8")


# =============================================================================
# UPLOAD
# =============================================================================

def upload_documents(force_reupload: bool = False) -> dict:
    """
    Upload cac file PDF tu data/landing/legal/ len PageIndex.

    Chi upload PDF vi PageIndex.submit_document() chi nhan PDF.
    Markdown files (data/standardized/) khong duoc ho tro truc tiep.

    Args:
        force_reupload: Neu True, upload lai du da upload truoc do.

    Returns:
        dict: {filename -> doc_id}
    """
    client = _get_client()
    doc_ids = {} if force_reupload else _load_doc_ids()

    pdf_files = list(LANDING_LEGAL_DIR.glob("*.pdf"))
    if not pdf_files:
        print(f"[WARN] Khong tim thay file PDF trong: {LANDING_LEGAL_DIR}")
        return doc_ids

    print(f"[INFO] Tim thay {len(pdf_files)} file PDF de upload.")

    for pdf_file in pdf_files:
        filename = pdf_file.name

        if filename in doc_ids and not force_reupload:
            print(f"  [SKIP] {filename} (da upload, doc_id={doc_ids[filename]})")
            continue

        try:
            print(f"  [UPLOAD] {filename} ({pdf_file.stat().st_size // 1024} KB)...")
            result = client.submit_document(str(pdf_file))
            doc_id = result.get("doc_id", "")
            doc_ids[filename] = doc_id
            print(f"  [OK] {filename} -> doc_id={doc_id}")
        except Exception as e:
            print(f"  [ERROR] Upload {filename} that bai: {e}")

    _save_doc_ids(doc_ids)
    print(f"\n[OK] Da luu {len(doc_ids)} doc_ids vao: {DOC_IDS_FILE}")
    return doc_ids


# =============================================================================
# SEARCH
# =============================================================================

def pageindex_search(query: str, top_k: int = 5) -> list[dict]:
    """
    Vectorless retrieval su dung PageIndex.
    Dung lam fallback khi hybrid search khong co ket qua tot.

    Quy trinh:
        1. Lay danh sach doc_ids da upload (tu cache file)
        2. Submit query den tung document
        3. Cho ket qua (polling voi timeout)
        4. Gop ket qua tu tat ca documents
        5. Sap xep theo score va tra ve top_k

    Args:
        query: Cau truy van (tieng Viet hoac tieng Anh)
        top_k: So luong ket qua toi da

    Returns:
        List of {
            'content': str,        # Noi dung doan van tim duoc
            'score': float,        # Relevance score
            'metadata': dict,      # source, doc_id
            'source': 'pageindex'  # Danh dau nguon retrieval (bat buoc cho test)
        }
        Sorted by score descending.

    Raises:
        RuntimeError: Neu chua co API key hoac chua upload documents.
    """
    if not PAGEINDEX_API_KEY:
        raise RuntimeError(
            "PAGEINDEX_API_KEY chua duoc dat. "
            "Hay tao file .env voi: PAGEINDEX_API_KEY=pi_xxx"
        )

    doc_ids = _load_doc_ids()
    if not doc_ids:
        raise RuntimeError(
            "Chua co documents duoc upload. "
            "Hay chay upload_documents() truoc."
        )

    client = _get_client()
    all_results = []

    for filename, doc_id in doc_ids.items():
        if not doc_id:
            continue
        try:
            # Submit query (async)
            submit_resp = client.submit_query(doc_id=doc_id, query=query)
            retrieval_id = submit_resp.get("retrieval_id", "")
            if not retrieval_id:
                continue

            # Polling cho ket qua (timeout 30s)
            result_data = None
            for attempt in range(15):  # 15 lan x 2s = 30s timeout
                time.sleep(2)
                retrieval_resp = client.get_retrieval(retrieval_id=retrieval_id)
                status = retrieval_resp.get("status", "")
                if status == "completed":
                    result_data = retrieval_resp
                    break
                elif status in ("failed", "error"):
                    break

            if not result_data:
                continue

            # Parse ket qua tu PageIndex response
            # Ket qua co the la: result_data["results"] hoac result_data["pages"]
            raw_results = (
                result_data.get("results") or
                result_data.get("pages") or
                result_data.get("nodes") or
                []
            )

            for item in raw_results[:top_k]:
                # Normalize ket qua (cau truc co the khac nhau tuy version API)
                content = (
                    item.get("text") or
                    item.get("content") or
                    item.get("page_content") or
                    str(item)
                )
                score = float(item.get("score", item.get("relevance", 0.5)))

                all_results.append({
                    "content": content,
                    "score": score,
                    "metadata": {
                        "source": filename,
                        "doc_id": doc_id,
                        "page": item.get("page_number", item.get("page", None)),
                    },
                    "source": "pageindex"  # Bat buoc - de test nhan ra
                })

        except Exception as e:
            print(f"  [WARN] Query {filename} that bai: {e}")
            continue

    # Sap xep descending theo score va lay top_k
    all_results.sort(key=lambda x: x["score"], reverse=True)
    return all_results[:top_k]


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    import sys
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

    print("=" * 60)
    print("Task 8: PageIndex Vectorless RAG")
    print("=" * 60)

    if not PAGEINDEX_API_KEY:
        print()
        print("[WARNING] PAGEINDEX_API_KEY chua duoc dat!")
        print()
        print("Huong dan:")
        print("  1. Dang ky tai: https://pageindex.ai/developer")
        print("  2. Copy API key (dang pi_xxx)")
        print("  3. Tao file .env ben canh file nay:")
        print(f"     {Path(__file__).parent.parent / '.env'}")
        print("  4. Them dong: PAGEINDEX_API_KEY=pi_xxx")
        print("  5. Chay lai: python src/task8_pageindex_vectorless.py")
        print()
        print("Sau khi co API key, chay:")
        print("  python -c \"from src.task8_pageindex_vectorless import upload_documents; upload_documents()\"")
    else:
        print(f"[OK] PAGEINDEX_API_KEY da duoc dat.")

        # Kiem tra xem da upload chua
        doc_ids = _load_doc_ids()
        if not doc_ids:
            print("\n[INFO] Chua co documents. Dang upload...")
            upload_documents()
        else:
            print(f"[OK] Da co {len(doc_ids)} documents trong cache: {list(doc_ids.keys())}")

        # Test query
        print("\nTest query...")
        try:
            results = pageindex_search("hinh phat su dung ma tuy", top_k=3)
            if not results:
                print("  Khong co ket qua.")
            for r in results:
                print(f"  [score={r['score']:.3f}] [{r['metadata']['source']}]")
                print(f"    {r['content'][:120]}...")
        except Exception as e:
            print(f"  [ERROR] {e}")

    print("\n" + "=" * 60)
    print("[DONE]")
