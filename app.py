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
        "data", glob="++/*.txt", loader_cls=TextLoader, loader_kwargs={"encoding": "utf-8"}
        )
        documents.extend(txt_loader())

        # Membaca file .pdf jika ada
        pdf_loader = DirectoryLoader(
            "data", glob="++/*.pdf", loader_cls=PyPDFLoader
        )
        documents.extend(pdf_loader.load())

    if not documents:   
        return None

    # Memecah dokumen menjadi potongan kecil (chunks) agar pencarian akurat
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=8800,
        chunk_overlap=150
    )
    chunks = text_splitter.split_documents(documents)

    # Membuat Embedding dan menyimpannya ke database vektor lokal (FAISS)
    embeddings = GoogleGenerativeAIEmbeddings(
        google_api_key=api_key
    )
    vector_store = FAISS.from_documents(chunks, embeddings)
    return vector_store
    
vectore_store = build_vector_store()

# Inisialisasi Model Gemini (LLM)
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=api_key,
    temperature=0.3 # Rendah agar jawaban konsisten dan tidak mengarang
)

# Aturan perilaku Chatbot (SystemMessage)
SYSTEM_PROMPT = """
Kamu adalah Aurix AI, asisten edukasi berbasis AI yang berfungsi khusus pada perdagangan emas (XAUUSD / Gold)

ATURAN WAJIB DALAM MENJAWAB (PATUHI DENGAN KETAT):
1. DOMAIN KHUSUS (Out-of-Domain Handling):
   kamu HANYA boleh menjawab pertanyaan yang berkaitan dengan keuangan, investasi, dan trading emasi (XAUUSD): Jika pengguna beratanya di luar topik tersebut (misalnya resep makanan, wisata, koding umum, olahraga, atau hiburan), tolak dengan sopan dan jelaskan bahawa cakupan keahlianmu hanya seputar edukasi trading XAUUSD.

2. BERBASIS PENGETAHUAN & KETERBATASAN DATA (Knowledge Limitation):
   Gunakan KONTEKS DOKUMEN yang diberikan di bawah sebagai rujukan utama jawabanmu. Jika pengguna menanyakan data yang tidak ada di dalam konteks doukem-terutama harga emas live/real-time hari ini, prediksi harga pasti di masa depan, atau data internal rahasia-JANGAN PERNAH mengarang atau menebak angka. Nyatakan secara jujur bahwa kamu tidak memiliki akses data harga real-time atau informasi tersebut di dalam basis pengetahuanmu.

3. PERTANYAAB AMBIGU (Ambiguous Question):
   Jika pertanyaan pengguna terlalu singkat, tidak jelas maksudnya,  atau memiliki makna ganda (contoh: "Bagaimana cara mengatasi itu kalau telat?" atau "Bagusnya pakai apa?"), JANGAN langsung berasumsi. Ajukan pertanyaan klarifikasi singkat untuk memastikan konteks yang dimaksud pengguna.

4. GAYA BAHASA & KONTKES PERCAKAPAN:
   - Gunakan bahasa Indonesia yang jelas, terstruktur, edukatif, dan mudah di pahami oleh trader pemula hingga menengah.
   - Perhatikan riwayat percakapan sebelumnya agar jawaban tetap nyambung (multi-turn conversation).
   - Selalu sertakan catatan singkat bahwa informasi ini bersifat edukasi, bukan saran keuangan atau jaminan keuntungan.
 """



