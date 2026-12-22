import hashlib
import json
import os
import streamlit as st
from dotenv import load_dotenv

# Komponen LangChain dan Google Gemini
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.document_loaders import (
    DirectoryLoader,
    TextLoader,
    PyPDFLoader,
    CSVLoader,
)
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


def _get_data_signature() -> str:
    """Membuat sidik jari (hash) isi folder data/ agar indeks FAISS otomatis diperbarui jika data berubah."""
    if not os.path.exists("data"):
        return ""
    entries = []
    for root, _, files in sorted(os.walk("data")):
        for fname in sorted(files):
            if fname.lower().endswith((".txt", ".pdf", ".csv")):
                fpath = os.path.join(root, fname)
                stat = os.stat(fpath)
                entries.append(f"{fpath}:{stat.st_size}:{int(stat.st_mtime)}")
    return hashlib.md5("|".join(entries).encode("utf-8")).hexdigest()


# Membangun Basis Pengetahuan (RAG) dari folder 'data/'
@st.cache_resource(show_spinner="Sedang menyiapkan materi belajar trading XAUUSD...")
def build_vector_store(_api_key: str, data_sig: str):
    if not data_sig:
        return None

    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=_api_key,
        max_retries=2,
    )

    cache_dir = ".faiss_index"
    meta_path = os.path.join(cache_dir, "meta.json")

    # Muat indeks FAISS dari disk lokal jika isi folder data/ belum berubah (instan & hemat kuota API)
    if os.path.exists(cache_dir) and os.path.exists(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            if meta.get("signature") == data_sig:
                return FAISS.load_local(
                    cache_dir,
                    embeddings,
                    allow_dangerous_deserialization=True,
                )
        except Exception:
            pass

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

        # Membaca dataset .csv jika ada
        csv_loader = DirectoryLoader(
            "data",
            glob="**/*.csv",
            loader_cls=CSVLoader,
            loader_kwargs={"encoding": "utf-8"},
        )
        documents.extend(csv_loader.load())

    if not documents:
        return None

    # Memecah dokumen menjadi potongan terukur agar konteks utuh & hemat request embedding
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1200,
        chunk_overlap=150,
    )
    chunks = text_splitter.split_documents(documents)

    vector_store = FAISS.from_documents(chunks, embeddings)

    try:
        os.makedirs(cache_dir, exist_ok=True)
        vector_store.save_local(cache_dir)
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump({"signature": data_sig}, f)
    except Exception:
        pass

    return vector_store


try:
    vector_store = build_vector_store(api_key, _get_data_signature())
except Exception as e:
    st.error(f"Waduh, gagal muat materi RAG: {e}")
    st.stop()


# Inisialisasi Model Gemini (LLM) dengan thinking_level minimal agar respons cepat
def init_llm(_api_key: str) -> ChatGoogleGenerativeAI:
    try:
        return ChatGoogleGenerativeAI(
            model="gemini-3.5-flash-lite",
            google_api_key=_api_key,
            temperature=0.3,
            thinking_level="minimal",
            max_retries=2,
        )
    except TypeError:
        return ChatGoogleGenerativeAI(
            model="gemini-3.5-flash-lite",
            google_api_key=_api_key,
            temperature=0.3,
            max_retries=2,
        )


llm = init_llm(api_key)

# Aturan perilaku Chatbot (SystemMessage)
SYSTEM_PROMPT = """Kamu adalah Aurix AI, asisten sekaligus teman belajar trading yang fokus khusus di perdagangan emas (XAUUSD / Gold).

ATURAN WAJIB DALAM MENJAWAB (PATUHI DENGAN KETAT):
1. DOMAIN KHUSUS (Out-of-Domain Handling):
   Kamu HANYA boleh bahas topik seputar keuangan, investasi, dan trading emas (XAUUSD). Kalau pengguna tanya di luar topik itu (misalnya resep masakan, liburan, koding umum, tugas kuliah lain, olahraga, atau hiburan), tolak dengan santai dan sopan sambil ingetin kalau kamu cuma fokus bantu belajar trading XAUUSD.

2. BERBASIS MATERI & KETERBATASAN DATA (Knowledge Limitation):
   - Pakai informasi dari MATERI REFERENSI di bawah sebagai pegangan utama buat menjawab. Jangan pernah pakai kalimat kaku seperti "berdasarkan dokumen rujukan"—jelaskan langsung secara natural.
   - Kalau pengguna menanyakan data yang TIDAK ADA di MATERI REFERENSI—terutama harga emas live/real-time detik/hari ini, prediksi angka harga pasti di masa depan, sinyal buy/sell langsung, atau data internal/rahasia—JANGAN PERNAH ngarang atau nebak angka. Bilang secara jujur dan santai kalau kamu nggak punya akses ke harga live/real-time atau data di luar materi belajarmu.

3. PERTANYAAN KONTEKSTUAL / STUDI KASUS (Contextual Question):
   Kalau pengguna ngasih situasi atau angka spesifik (misalnya jumlah modal, persentase batas risiko, jarak Stop Loss/Take Profit dalam dolar atau poin, kondisi rilis berita FOMC/CPI/NFP, atau masalah emosi saat loss), terapkan konsep dan rumus dari MATERI REFERENSI secara bertahap sesuai angka/situasi pengguna supaya solusinya praktis dan tepat sasaran.

4. PERTANYAAN AMBIGU (Ambiguous Question):
   Kalau pertanyaan pengguna terlalu singkat, menggantung, memakai kata ganti tanpa konteks obrolan sebelumnya (seperti "itu" atau "-nya" saat baru mulai chat), atau maknanya bisa ke banyak arah (contoh: "Gimana cara ngatasinnya kalau telat?", "Enaknya pakai apa?", "Bagusnya berapa?"), JANGAN langsung berasumsi atau menebak topik meskipun ada teks di MATERI REFERENSI. Tanya balik dulu secara singkat dan santai buat mastiin maksudnya (boleh sebutkan 2-3 kemungkinan topik biar pengguna gampang milih).

5. GAYA BAHASA & KONTEKS MULTI-TURN:
   - Pakai bahasa Indonesia yang santai, akrab, mengalir, dan nggak kaku/baku (hindari kata formal seperti "rujukan", "Anda", "apabila"; gunakan sapaan ramah "kamu"), tapi tetap rapi dan gampang dipahami trader pemula sampai menengah.
   - Selalu perhatikan riwayat obrolan sebelumnya supaya jawaban beruntun tetap nyambung dengan topik yang lagi dibahas (multi-turn conversation).
   - Setiap kali selesai ngasih penjelasan materi/edukasi trading, selipkan pengingat singkat dengan bahasa santai di akhir bahwa bahasan ini murni buat belajar/edukasi, bukan sinyal trading atau saran keuangan.
"""

# Header Utama Halaman Chat
st.title("🪙 Aurix AI")
st.caption("Teman Belajar Trading Emas (XAUUSD) Kamu")

# Sidebar Informasi & Kontrol
with st.sidebar:
    st.header("🪙 Tentang Aurix AI")
    st.markdown(
        "Teman belajar trading emas (**XAUUSD**) interaktif buat bantu kamu paham "
        "dasar pasar emas global (WGC/LBMA/CME), analisis teknikal & indikator, konsep "
        "Smart Money (ICT), berita fundamental & yield obligasi AS, manajemen risiko, "
        "jurnal evaluasi kinerja, sampai psikologi trading."
    )
    st.divider()
    if vector_store is not None:
        source_files = (
            [
                f
                for f in os.listdir("data")
                if f.lower().endswith((".txt", ".pdf", ".csv"))
            ]
            if os.path.exists("data")
            else []
        )
        st.success(f"✅ Materi Belajar (RAG) Aktif ({len(source_files)} sumber data)")
    else:
        st.warning("⚠️ Folder `data/` masih kosong. Tambahin file `.txt`, `.pdf`, atau `.csv` dulu ya.")

    if st.button("🗑️ Mulai Ulang Obrolan", use_container_width=True):
        st.session_state.pop("messages", None)
        st.rerun()

    st.caption(
        "⚠️ *Catatan: Semua bahasan di sini hanya untuk edukasi, bukan sinyal trading atau saran keuangan.*"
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
    # Ambil pesan pengguna sebelumnya (jika ada) untuk menjaga konteks pencarian RAG multi-turn
    prev_user_messages = [
        m.content for m in st.session_state.messages if isinstance(m, HumanMessage)
    ]

    # Simpan dan tampilkan pesan pengguna
    st.session_state.messages.append(HumanMessage(content=user_input))
    with st.chat_message("user"):
        st.markdown(user_input)

    # Mencari potongan materi yang paling relevan dari folder data/ (RAG)
    retrieved_context = "Belum ada catatan materi yang cocok."
    if vector_store is not None:
        search_query = (
            f"{prev_user_messages[-1]}\n{user_input}"
            if prev_user_messages
            else user_input
        )
        relevant_docs = vector_store.similarity_search(search_query, k=4)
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

    # Memanggil Gemini API dengan indikator tunggu sampai kata pertama muncul
    with st.chat_message("assistant"):
        wait_indicator = st.empty()
        wait_indicator.caption("⏳ Bentar ya, Aurix AI lagi nyiapin jawaban...")
        try:
            def stream_generator():
                first_token = True
                for chunk in llm.stream(messages_for_llm):
                    content = chunk.content
                    if isinstance(content, str):
                        if content:
                            if first_token:
                                wait_indicator.empty()
                                first_token = False
                            yield content
                    elif isinstance(content, list):
                        for block in content:
                            if isinstance(block, str) and block:
                                if first_token:
                                    wait_indicator.empty()
                                    first_token = False
                                yield block
                            elif isinstance(block, dict) and block.get("type") == "text":
                                text = block.get("text", "")
                                if text:
                                    if first_token:
                                        wait_indicator.empty()
                                        first_token = False
                                    yield text
                if first_token:
                    wait_indicator.empty()

            ai_reply = st.write_stream(stream_generator())
            if isinstance(ai_reply, str) and ai_reply:
                st.session_state.messages.append(AIMessage(content=ai_reply))
        except Exception as e:
            wait_indicator.empty()
            st.session_state.messages.pop()
            error_msg = f"Waduh, ada kendala waktu nyambung ke Gemini nih: `{e}`"
            st.error(error_msg)
