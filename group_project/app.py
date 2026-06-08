import streamlit as st
import time

# --- MOCK FUNCTIONS / PLACEHOLDERS CHO BACKEND RAG ---
def mock_retrieve_documents(query):
    """
    Mock function mô phỏng bước Retrieval.
    Nhận vào câu hỏi (query) và trả về danh sách các tài liệu liên quan.
    Sau này bạn thay thế hàm này bằng kết nối tới Vector Database/Retriever thực tế của bạn.
    """
    # Trả về dữ liệu giả lập (mock data)
    return [
        {
            "id": "doc_01",
            "title": "Luật Phòng, chống ma túy 2021",
            "content": "Điều 5. Các hành vi bị nghiêm cấm: 1. Trồng cây có chứa chất ma túy, hướng dẫn trồng cây có chứa chất ma túy. 2. Sản xuất, tàng trữ, vận chuyển, mua bán, trao đổi, tặng cho, trái phép chất ma túy...",
            "source": "Luật số 73/2021/QH14"
        },
        {
            "id": "doc_02",
            "title": "Nghị định 105/2021/NĐ-CP",
            "content": "Quy định chi tiết và hướng dẫn thi hành một số điều của Luật Phòng, chống ma túy. Chương II quy định về công tác cai nghiện ma túy...",
            "source": "Nghị định của Chính phủ"
        }
    ]

def mock_generate_answer(query, context_docs, chat_history):
    """
    Mock function mô phỏng bước Generation.
    Nhận vào câu hỏi, ngữ cảnh (các tài liệu đã retrieve), và lịch sử chat để sinh ra câu trả lời.
    Sau này bạn thay thế hàm này bằng kết nối tới LLM (ví dụ: OpenAI API, Gemini, Llama...) của bạn.
    """
    # Tạo câu trả lời giả lập với trích dẫn
    time.sleep(1) # Giả lập độ trễ của AI khi generate text
    
    answer = (
        f"Dựa trên các tài liệu pháp luật hiện hành, các hành vi bị nghiêm cấm liên quan đến ma túy bao gồm "
        f"việc trồng cây có chứa chất ma túy, cũng như sản xuất, tàng trữ, vận chuyển, mua bán trái phép "
        f"chất ma túy [1]. \n\n"
        f"Ngoài ra, công tác cai nghiện ma túy cũng được quy định chi tiết trong các văn bản dưới luật nhằm "
        f"hướng dẫn thi hành [2].\n\n"
        f"Bạn có muốn hỏi chi tiết hơn về các quy định cai nghiện hay hình phạt cụ thể không?"
    )
    return answer

# --- CẤU HÌNH GIAO DIỆN STREAMLIT ---
st.set_page_config(
    page_title="Trợ lý Pháp luật Ma túy",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- QUẢN LÝ TRẠNG THÁI (SESSION STATE) ---
# Lưu trữ lịch sử trò chuyện để hỗ trợ follow-up questions
if "messages" not in st.session_state:
    st.session_state.messages = []
    # Thêm câu chào mừng mặc định
    st.session_state.messages.append({
        "role": "assistant",
        "content": "Xin chào! Tôi là Trợ lý AI tư vấn pháp luật về phòng chống ma túy. Tôi có thể giúp gì cho bạn hôm nay?",
        "citations": []
    })

# --- GIAO DIỆN CHÍNH ---
st.title("⚖️ Trợ lý Pháp luật về Ma túy (RAG Chatbot)")
st.markdown("Hệ thống tư vấn tự động dựa trên cơ sở dữ liệu pháp luật hiện hành.")

# Vùng hiển thị lịch sử chat
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        # Nếu có trích dẫn tài liệu (đối với tin nhắn của assistant), hiển thị chúng trong một Expander
        if "citations" in message and message["citations"]:
            with st.expander("📚 Xem tài liệu nguồn (Citations)"):
                for idx, doc in enumerate(message["citations"], 1):
                    st.markdown(f"**[{idx}] {doc['title']}**")
                    st.markdown(f"*{doc['source']}*")
                    st.info(doc['content'])

# Vùng nhập câu hỏi của người dùng (Chat Input)
if prompt := st.chat_input("Nhập câu hỏi pháp lý của bạn vào đây..."):
    # 1. Hiển thị tin nhắn của người dùng ngay lập tức
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # 2. Xử lý câu trả lời của Assistant
    with st.chat_message("assistant"):
        # Hiển thị loading spinner trong lúc chờ xử lý
        with st.spinner("Đang tra cứu tài liệu pháp luật và phân tích..."):
            # Lấy lịch sử trò chuyện để làm context cho follow-up questions
            chat_history = st.session_state.messages[:-1]
            
            # --- BƯỚC RETRIEVAL ---
            # Gọi mock function để lấy tài liệu
            retrieved_docs = mock_retrieve_documents(prompt)
            
            # --- BƯỚC GENERATION ---
            # Gọi mock function để sinh câu trả lời
            response_content = mock_generate_answer(prompt, retrieved_docs, chat_history)
            
        # Hiển thị câu trả lời
        st.markdown(response_content)
        
        # Hiển thị tài liệu nguồn trong expander (Source Documents)
        if retrieved_docs:
            with st.expander("📚 Xem chi tiết tài liệu nguồn được trích dẫn"):
                for idx, doc in enumerate(retrieved_docs, 1):
                    st.markdown(f"**[{idx}] {doc['title']}**")
                    st.markdown(f"*{doc['source']}*")
                    st.info(doc['content'])
        
        # 3. Lưu câu trả lời của assistant vào session state để dùng cho các câu hỏi sau
        st.session_state.messages.append({
            "role": "assistant",
            "content": response_content,
            "citations": retrieved_docs
        })

# --- SIDEBAR (Hiển thị thêm thông tin cài đặt) ---
with st.sidebar:
    st.header("Về hệ thống")
    st.write("Giao diện Frontend Streamlit cho hệ thống RAG tư vấn luật phòng chống ma túy.")
    st.write("Các tính năng đã tích hợp:")
    st.markdown("- [x] Giao diện Chat trực quan")
    st.markdown("- [x] Quản lý ngữ cảnh (Conversation Memory)")
    st.markdown("- [x] Hiển thị trích dẫn (Citations)")
    st.markdown("- [x] Hiển thị Tài liệu nguồn (Source Documents)")
    st.markdown("- [x] Pipeline RAG placeholders")
    
    st.divider()
    
    if st.button("Xóa lịch sử trò chuyện", type="primary"):
        # Reset lại session_state và khởi động lại luồng
        st.session_state.messages = []
        st.rerun()
