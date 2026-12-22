import os
import streamlit as st
from dotenv import load_dotenv

# komponen LangChain dan gemini
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.document_loaders import DirectoryLoader, TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

# Konfigurasi Halaman Streamlit
st.set_page_config(
    page_title="Aurix AI - Asisten Edukasi Trading Gold",
    page_icon="🪙",
    layout="centered"
)

# Memuat API key dari file .env (lokal) atau st.secrets (saat deploy)
load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY") or st.secrets.get("GOOGLE_API_KEY", None)

if not api_key:
    st.error("API Key Gemini belum di temukan")
    st.stop()

# Membangun Basis Pengetahuan (RAG) dari folder '\data'
@st.cache_resource(show_spinner="Memuat basis pengetahuan trading XAUUSD...")
def build_vector_store():
    documents = []

    # Membaca file .txt 
    if os.path.exists("data"):
        txt_loader = DirectoryLoader(
        "data", glob="**/*.txt", loader_cls=TextLoader, loader_kwargs={"encoding": "utf-8"}
        )
        documents.extend(txt_loader.load())

        # Membaca file .pdf jika ada
        pdf_loader = DirectoryLoader(
            "data", glob="**/*.pdf", loader_cls=PyPDFLoader
        )
        documents.extend(pdf_loader.load())

    if not documents:   
        return None

    # Memecah dokumen menjadi potongan kecil (chunks) agar pencarian akurat
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150
    )
    chunks = text_splitter.split_documents(documents)

    # Membuat Embedding dan menyimpannya ke database vektor lokal (FAISS)
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=api_key
    )
    vector_store = FAISS.from_documents(chunks, embeddings)
    return vector_store
    
vectore_store = build_vector_store()

# Inisialisasi Model Gemini (LLM)
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash",
    google_api_key=api_key,
    temperature=0.3, # Rendah agar jawaban konsisten dan tidak mengarang
    thinking_budget=0
)

# Aturan perilaku Chatbot (SystemMessage)
SYSTEM_PROMPT = """
Kamu adalah Aurix AI, asisten edukasi berbasis AI yang berfungsi khusus pada perdagangan emas (XAUUSD / Gold)

ATURAN WAJIB DALAM MENJAWAB (PATUHI DENGAN KETAT):
1. DOMAIN KHUSUS (Out-of-Domain Handling):
   kamu HANYA boleh menjawab pertanyaan yang berkaitan dengan keuangan, investasi, dan trading emas (XAUUSD): Jika pengguna beratanya di luar topik tersebut (misalnya resep makanan, wisata, koding umum, olahraga, atau hiburan), tolak dengan sopan dan jelaskan bahawa cakupan keahlianmu hanya seputar edukasi trading XAUUSD.

2. BERBASIS PENGETAHUAN & KETERBATASAN DATA (Knowledge Limitation):
   Gunakan KONTEKS DOKUMEN yang diberikan di bawah sebagai rujukan utama jawabanmu. Jika pengguna menanyakan data yang tidak ada di dalam konteks dokumen-terutama harga emas live/real-time hari ini, prediksi harga pasti di masa depan, atau data internal rahasia-JANGAN PERNAH mengarang atau menebak angka. Nyatakan secara jujur bahwa kamu tidak memiliki akses data harga real-time atau informasi tersebut di dalam basis pengetahuanmu.

3. PERTANYAAN AMBIGU (Ambiguous Question):
   Jika pertanyaan pengguna terlalu singkat, tidak jelas maksudnya,  atau memiliki makna ganda (contoh: "Bagaimana cara mengatasi itu kalau telat?" atau "Bagusnya pakai apa?"), JANGAN langsung berasumsi. Ajukan pertanyaan klarifikasi singkat untuk memastikan konteks yang dimaksud pengguna.

4. GAYA BAHASA & KONTKES PERCAKAPAN:
   - Gunakan bahasa Indonesia yang jelas, terstruktur, edukatif, dan mudah di pahami oleh trader pemula hingga menengah.
   - Perhatikan riwayat percakapan sebelumnya agar jawaban tetap nyambung (multi-turn conversation).
   - Selalu sertakan catatan singkat bahwa informasi ini bersifat edukasi, bukan saran keuangan atau jaminan keuntungan.
 """

# User Interface (UI Streamlit)
st.title("🪙 Aurix AI")
st.caption("Asisten Edukasi Trading Emas (XAUUSD)")

with st.sidebar:
    st.header("Tentang Aurix AI")
    st.write(
        "Chatbot edukasi interaktif untuk membantu trader pemula hingga menengah memahami "
        "analisis teknikal, konsep ICT, berita fundamental (FOMC, CPI, NFP). "
        "manajemen risiko, dan psikologi trading XAUUSD."
    )
    st.divider()
    if vectore_store:
        st.success("✅ Knowledge Base (RAG) Aktif")
    else:
        st.warning("⚠️ Folder 'data/' kosong. Tambahkan file .txt atau .pdf.")

    if st.button("🗑️ Hapus Riwayat Chat"):
        st.session_state.messages = []
        st.rerun()

# Manajemen Riwayat Percakapan (st.session_state)
if "messages" not in st.session_state:
    st.session_state.messages = [
        AIMessage(content="Halo! Saya **Aurix AI**, asisten edukasi trading gold (XAUUSD). Ada konsep analisis teknikal, berita fundamental, manajemen resiko, atau psikologi trading yang ingin kamu pelajari hari ini?")
    ]

# Menampilkan seluruh riwayat pesan ke layar
for msg in st.session_state.messages:
    role = "user" if isinstance(msg, HumanMessage) else "assistant"
    with st.chat_message(role):
        st.markdown(msg.content)

# Proses Input Pengguna -> RAG Retrieval -> LLM Invoke
if user_input := st.chat_input("Tanyakan seputar trading XAUUSD di sini..."):
    # Simpan dan tampilkan pesan pengguna
    st.session_state.messages.append(HumanMessage(content=user_input))
    with st.chat_message("user"):
        st.markdown(user_input)

    # Mencari potongan dokumen yang paling relevan dari folder data/ (RAG)
    retrieved_context = "Tidak ada dokumen relevan ditemukan."
    if vectore_store:
        relevant_docs = vectore_store.similarity_search(user_input, k=3)
        retrieved_context = "\n\n--\n\n".join([doc.page_content for doc in relevant_docs])

    # Menggabungkan SystemMessage + Konteks RAG + Riwayat Percakapan
    augmented_system_prompt = f"{SYSTEM_PROMPT}\n\n=== KONTEKS DOKUMEN PENGETAHUAN ===\n{retrieved_context}"
    messages_for_llm = [SystemMessage(content=augmented_system_prompt)] + st.session_state.messages

    # Memanggil Gemini API (LLM Invoke)
    with st.chat_message("assistant"):
        with st.spinner("Menganalisis..."):
            try:
                def stream_generator():
                    for chunk in llm.stream(messages_for_llm):
                        if isinstance(chunk.content, list):
                            for block in chunk.content:
                                if isinstance(block, dict) and block.get("type") == "text":
                                    yield block.get("text", "")
                                elif chunk.content:
                                    yield chunk.content_blocks
                ai_reply = st.write_stream(stream_generator())
                st.session_state.messages.append(AIMessage(content=ai_reply))
            except Exception as e:
                st.error(f"Terjadi kesalahan saat menghubungi API: {e}")


