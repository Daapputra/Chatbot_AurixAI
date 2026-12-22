import os
import streamlit as st
from dotenv import load_dotenv

# Komponen LangChain dan Google Gemini
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.document_loaders import DirectoryLoader, TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

# Konfigurasi Halaman Streamlit
st.set_page_config(
    page_title="Aurix AI - Teman Belajar Trading Gold",
    page_icon="🪙",
    layout="centered",
)


def get_api_key() -> str | None:
    """Memuat API key dari file .env (lokal) atau st.secrets (saat deploy)."""
    load_dotenv()
    key = os.getenv("GOOGLE_API_KEY")
    if key:
        return key.strip()
    try:
        if "GOOGLE_API_KEY" in st.secrets:
            return str(st.secrets["GOOGLE_API_KEY"]).strip()
    except Exception:
        pass
    return None


api_key = get_api_key()

if not api_key:
    st.error(
        "API Key Gemini belum ketemu nih. Isi dulu `GOOGLE_API_KEY=...` di file `.env` "
        "(kalau jalanin lokal) atau di menu **Secrets** (kalau di Streamlit Cloud)."
    )
    st.stop()


# Membangun Basis Pengetahuan (RAG) dari folder 'data/'
@st.cache_resource(show_spinner="Lagi nyiapin materi belajar trading XAUUSD...")
def build_vector_store(_api_key: str):
    documents = []

    if os.path.exists("data"):
        # Membaca file .txt
        txt_loader = DirectoryLoader(
            "data",
            glob="**/*.txt",
            loader_cls=TextLoader,
            loader_kwargs={"encoding": "utf-8"},
        )
        documents.extend(txt_loader.load())

        # Membaca file .pdf jika ada
        pdf_loader = DirectoryLoader(
            "data",
            glob="**/*.pdf",
            loader_cls=PyPDFLoader,
        )
        documents.extend(pdf_loader.load())

    if not documents:
        return None

    # Memecah dokumen menjadi potongan kecil (chunks) agar pencarian akurat
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150,
    )
    chunks = text_splitter.split_documents(documents)

    # Membuat Embedding dan menyimpannya ke database vektor lokal (FAISS)
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=_api_key,
    )
    vector_store = FAISS.from_documents(chunks, embeddings)
    return vector_store


try:
    vector_store = build_vector_store(api_key)
except Exception as e:
    st.error(f"Waduh, gagal muat materi RAG: {e}")
    st.stop()

# Inisialisasi Model Gemini (LLM)
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash",
    google_api_key=api_key,
    temperature=0.3,  # Rendah agar jawaban konsisten dan tidak mengarang
    thinking_budget=0,
)

# Aturan perilaku Chatbot (SystemMessage)
SYSTEM_PROMPT = """Kamu adalah Aurix AI, asisten sekaligus teman belajar trading yang fokus khusus di perdagangan emas (XAUUSD / Gold).

ATURAN WAJIB DALAM MENJAWAB (PATUHI DENGAN KETAT):
1. DOMAIN KHUSUS (Out-of-Domain Handling):
   Kamu HANYA boleh bahas topik seputar keuangan, investasi, dan trading emas (XAUUSD). Kalau pengguna tanya di luar topik itu (misalnya resep masakan, liburan, koding umum, olahraga, atau hiburan), tolak dengan santai dan sopan sambil ingetin kalau kamu cuma fokus bantu belajar trading XAUUSD.

2. BERBASIS MATERI & KETERBATASAN DATA (Knowledge Limitation):
   Pakai informasi dari MATERI REFERENSI di bawah sebagai pegangan utama buat menjawab. Jangan pernah bilang kata kaku seperti "berdasarkan dokumen rujukan"—jelaskan langsung secara natural. Kalau pengguna menanyakan hal yang nggak ada di materi—terutama harga emas live/real-time hari ini, tebakan harga pasti ke depan, atau data rahasia—JANGAN PERNAH ngarang angka. Bilang aja secara jujur dan santai kalau kamu nggak punya akses ke harga live/real-time atau info tersebut.

3. PERTANYAAN AMBIGU (Ambiguous Question):
   Kalau pertanyaan pengguna terlalu singkat, kurang jelas, atau maknanya bisa ke mana-mana (contoh: "Gimana cara ngatasinnya kalau telat?" atau "Enaknya pakai apa?"), JANGAN langsung nebak. Tanya balik dulu secara singkat dan santai buat mastiin maksudnya.

4. GAYA BAHASA & KONTEKS OBROLAN:
   - Pakai bahasa Indonesia yang santai, akrab, mengalir, nggak kaku/baku (hindari kata formal seperti "rujukan", "anda", "apabila", dsb.; gunakan sapaan ramah seperti "kamu"), tapi tetap rapi dan gampang dipahami trader pemula sampai menengah.
   - Perhatikan obrolan sebelumnya supaya jawaban tetap nyambung (multi-turn conversation).
   - Selalu selipkan pengingat singkat dengan bahasa santai di akhir bahwa info ini murni buat belajar/edukasi, bukan ajakan entry, sinyal, atau saran keuangan.
"""

# Header Utama Halaman Chat
st.title("🪙 Aurix AI")
st.caption("Teman Belajar Trading Emas (XAUUSD) Kamu")

# Sidebar Informasi & Kontrol
with st.sidebar:
    st.header("🪙 Tentang Aurix AI")
    st.markdown(
        "Teman belajar trading emas (**XAUUSD**) interaktif buat bantu kamu paham "
        "dasar XAUUSD, analisis teknikal, konsep Smart Money (ICT), berita fundamental "
        "(FOMC, CPI, NFP), manajemen risiko, sampai psikologi trading."
    )
    st.divider()
    if vector_store is not None:
        st.success("✅ Materi Belajar (RAG) Aktif")
    else:
        st.warning("⚠️ Folder `data/` masih kosong. Tambahin file `.txt` atau `.pdf` dulu ya.")

    if st.button("🗑️ Mulai Ulang Obrolan", use_container_width=True):
        st.session_state.pop("messages", None)
        st.rerun()

    st.caption(
        "⚠️ *Catatan: Semua bahasan di sini cuma buat belajar ya, bukan sinyal trading atau saran keuangan.*"
    )

# Manajemen Riwayat Percakapan (st.session_state)
INITIAL_GREETING = (
    "Halo! Kenalin, aku **Aurix AI**, teman belajar trading emas (**XAUUSD**) kamu. "
    "Mau ngobrol atau tanya-tanya soal dasar XAUUSD, teknikal, berita fundamental, "
    "cara atur risiko, sampai psikologi trading? Santai aja, langsung ketik di bawah ya!"
)

if "messages" not in st.session_state:
    st.session_state.messages = [AIMessage(content=INITIAL_GREETING)]

# Menampilkan seluruh riwayat pesan ke layar
for msg in st.session_state.messages:
    role = "user" if isinstance(msg, HumanMessage) else "assistant"
    with st.chat_message(role):
        st.markdown(msg.content)

# Proses Input Pengguna -> RAG Retrieval -> LLM Stream
if user_input := st.chat_input("Tanya apa aja soal trading XAUUSD di sini..."):
    # Simpan dan tampilkan pesan pengguna
    st.session_state.messages.append(HumanMessage(content=user_input))
    with st.chat_message("user"):
        st.markdown(user_input)

    # Mencari potongan materi yang paling relevan dari folder data/ (RAG)
    retrieved_context = "Belum ada catatan materi yang cocok."
    if vector_store is not None:
        relevant_docs = vector_store.similarity_search(user_input, k=4)
        if relevant_docs:
            formatted_chunks = []
            for idx, doc in enumerate(relevant_docs, start=1):
                source = doc.metadata.get("source", "data")
                formatted_chunks.append(f"[Materi {idx}: {source}]\n{doc.page_content}")
            retrieved_context = "\n\n---\n\n".join(formatted_chunks)

    # Menggabungkan SystemMessage + Konteks RAG + Riwayat Percakapan
    augmented_system_prompt = (
        f"{SYSTEM_PROMPT}\n\n"
        f"=== MATERI REFERENSI ===\n{retrieved_context}\n========================"
    )
    messages_for_llm = [SystemMessage(content=augmented_system_prompt)] + st.session_state.messages

    # Memanggil Gemini API dengan streaming yang aman untuk string maupun list block
    with st.chat_message("assistant"):
        try:
            def stream_generator():
                for chunk in llm.stream(messages_for_llm):
                    content = chunk.content
                    if isinstance(content, str):
                        if content:
                            yield content
                    elif isinstance(content, list):
                        for block in content:
                            if isinstance(block, str) and block:
                                yield block
                            elif isinstance(block, dict) and block.get("type") == "text":
                                text = block.get("text", "")
                                if text:
                                    yield text

            ai_reply = st.write_stream(stream_generator())
            if isinstance(ai_reply, str) and ai_reply:
                st.session_state.messages.append(AIMessage(content=ai_reply))
        except Exception as e:
            error_msg = f"Waduh, ada kendala waktu nyambung ke Gemini nih: `{e}`"
            st.error(error_msg)
