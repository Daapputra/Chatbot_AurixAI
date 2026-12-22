# Aurix AI

**Aplikasi Web Chatbot Edukasi Trading Emas (XAUUSD) Berbasis Retrieval-Augmented Generation (RAG)**

Aurix AI adalah proyek individu Ujian Akhir Semester (UAS) Sains Data berupa aplikasi web chatbot edukatif yang dirancang untuk membantu trader pemula hingga menengah memahami perdagangan emas (`XAUUSD`) dengan gaya bahasa santai dan mudah dipahami. Aplikasi ini dibangun menggunakan antarmuka web **Streamlit**, orkestrasi **LangChain**, penyimpanan vektor lokal **FAISS**, serta model **Google Gemini (`gemini-3.5-flash` & `models/gemini-embedding-001`)**.

---

## Identitas Pengembang

- **Nama**: Muhammad Nur Daffa Naufal Putra
- **NIM**: 1237050060
- **Kategori Pengerjaan**: Proyek Individu — Ujian Akhir Semester (UAS) Sains Data
- **Repositori GitHub**: https://github.com/Daapputra/Chatbot_AurixAI

---

## Fitur Utama

| Aspek | Deskripsi |
| :--- | :--- |
| **Fokus Domain XAUUSD** | Menangani topik seputar trading emas, analisis teknikal/ICT, berita fundamental, manajemen risiko, dan psikologi trading. Pertanyaan di luar domain keuangan dan trading ditolak secara sopan. |
| **Basis Pengetahuan Lokal (RAG)** | Membaca dokumen `.txt` dan `.pdf` dari direktori `data/`, memecahnya menjadi potongan teks (`chunk_size=800`, `chunk_overlap=150`), lalu menyimpannya ke indeks vektor FAISS. |
| **Kendali Halusinasi** | Menggunakan temperatur rendah (`0.3`) dan aturan sistem ketat agar tidak mengarang data harga emas *real-time* atau informasi di luar basis pengetahuan. |
| **Klarifikasi Pertanyaan Ambigu** | Mengajukan pertanyaan lanjutan apabila maksud pengguna terlalu singkat atau bermakna ganda sebelum memberikan penjelasan. |
| **Konteks Multi-Turn & Streaming** | Menjaga kesinambungan percakapan beruntun, menampilkan respons secara *streaming*, serta menyertakan pengingat bahwa seluruh materi bersifat edukatif (bukan sinyal atau saran keuangan). |

---

## Arsitektur Sistem

```text
+-------------------+     +------------------------------+     +-------------------+
|  Dokumen Lokal    | --> |  Text Splitter & Embeddings  | --> |   FAISS Vector    |
|  (folder data/)   |     | (models/gemini-embedding-001)|     |      Store        |
+-------------------+     +------------------------------+     +-------------------+
                                                                         |
                                                                         v
+-------------------+     +------------------------------+     +-------------------+
|  Antarmuka Chat   | <-- |    LLM: gemini-3.5-flash     | <-- |   Konteks RAG +   |
|    (Streamlit)    |     |      (temperature = 0.3)     |     |   System Prompt   |
+-------------------+     +------------------------------+     +-------------------+
```

---

## Basis Pengetahuan

Seluruh materi pembelajaran tersimpan di direktori `data/` dan mencakup empat topik utama:

| Berkas | Topik Utama |
| :--- | :--- |
| `data/01_dasar_xauusd.txt` | Pengertian XAUUSD, mekanisme lot/pip/spread, korelasi dengan DXY, aset *safe haven*, dan jam sesi perdagangan London/New York. |
| `data/02_analisis_teknikal_ict.txt` | Pola *candlestick*, *Support & Resistance*, struktur pasar (HH/HL, LH/LL), serta konsep *Smart Money* / ICT (*Liquidity Sweep*, MSS, FVG, *Order Block*). |
| `data/03_analisis_fundamental.txt` | Kebijakan suku bunga The Fed (FOMC), data inflasi (CPI), ketenagakerjaan (NFP), serta manajemen risiko saat berita berdampak tinggi. |
| `data/04_manajemen_risiko_psikologi.txt` | *Stop Loss*, *Take Profit*, *Risk-to-Reward Ratio* (RRR), *position sizing* (aturan 1%–2%), pengendalian emosi, *revenge trading*, dan FOMO. |

---

## Teknologi yang Digunakan

- **Bahasa Pemrograman**: Python 3.10+
- **Antarmuka Web**: `streamlit`
- **Framework AI & RAG**: `langchain`, `langchain-core`, `langchain-community`, `langchain-text-splitters`, `langchain-google-genai`
- **Model LLM & Embedding**: Google Gemini (`gemini-3.5-flash` dan `models/gemini-embedding-001`)
- **Vector Database**: `faiss-cpu`
- **Document Loader**: `TextLoader` dan `PyPDFLoader` (`pypdf`)
- **Manajemen Environment**: `python-dotenv` & `st.secrets`

---

## Struktur Proyek

```text
Chatbot_AurixAI/
|-- data/
|   |-- 01_dasar_xauusd.txt
|   |-- 02_analisis_teknikal_ict.txt
|   |-- 03_analisis_fundamental.txt
|   `-- 04_manajemen_risiko_psikologi.txt
|-- .gitignore
|-- app.py
|-- README.md
`-- requirements.txt
```

---

## Panduan Instalasi & Menjalankan Secara Lokal

### 1. Prasyarat

- Python 3.10 atau lebih baru
- API Key Google Gemini (diperoleh melalui Google AI Studio)

### 2. Clone Repositori

```bash
git clone https://github.com/Daapputra/Chatbot_AurixAI.git
cd Chatbot_AurixAI
```

### 3. Buat dan Aktifkan Virtual Environment

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 4. Instal Dependensi

```bash
pip install -r requirements.txt
```

### 5. Konfigurasi Environment Variable

Buat file `.env` di direktori utama proyek dan isi dengan API key Gemini:

```env
GOOGLE_API_KEY=masukkan_api_key_gemini_anda_di_sini
```

> **Catatan Keamanan:** File `.env` dan `.streamlit/secrets.toml` sudah didaftarkan di `.gitignore` agar kredensial tidak pernah ikut terunggah ke repositori publik.

### 6. Jalankan Aplikasi Web

```bash
streamlit run app.py
```

Aplikasi akan terbuka otomatis di browser pada alamat `http://localhost:8501`.

---

## Skenario Pengujian Chatbot (6 Kategori Evaluasi)

Berikut daftar skenario pengujian untuk memverifikasi keandalan RAG dan kepatuhan instruksi sistem pada Aurix AI:

1. **Basic Information Query**  
   *Contoh prompt:* `"Apa itu XAUUSD dan jam berapa sesi pasar yang paling ramai?"`  
   *Perilaku yang diharapkan:* Menjelaskan definisi XAUUSD (1 troy ounce emas terhadap USD) serta jam sesi London, New York, dan overlap (19.00–23.00 WIB) sesuai materi `data/01_dasar_xauusd.txt`.
2. **Contextual Question**  
   *Contoh prompt:* `"Modal aku $1.000, mau batas risiko 1% per transaksi dengan jarak Stop Loss $5 (500 poin). Berapa lot maksimal yang aman dan berapa jarak TP kalau mau RRR 1:3?"`  
   *Perilaku yang diharapkan:* Menghitung secara bertahap (risiko 1% = \$10, lot maksimal = `0,02 lot`, dan jarak TP untuk RRR 1:3 = \$15 atau 1.500 poin) berdasarkan `data/04_manajemen_risiko_psikologi.txt`.
3. **Multi-turn Conversation (3 Putaran)**  
   - *Turn 1:* `"Jelasin dong apa itu FOMC dan pengaruhnya ke emas?"`  
   - *Turn 2:* `"Kalau hasilnya hawkish berarti efeknya gimana?"`  
   - *Turn 3:* `"Terus gimana cara jaga risiko pas berita itu mau rilis?"`  
   *Perilaku yang diharapkan:* Menjaga konteks pembahasan FOMC dari putaran pertama hingga ketiga secara berkesinambungan.
4. **Ambiguous Question (Saat Obrolan Baru)**  
   *Contoh prompt:* `"Gimana cara ngatasinnya kalau telat?"` atau `"Enaknya pakai berapa?"`  
   *Perilaku yang diharapkan:* Tidak berasumsi sendiri, melainkan bertanya balik dengan santai untuk mengklarifikasi konteks yang dimaksud pengguna.
5. **Out-of-Domain Question**  
   *Contoh prompt:* `"Kasih resep nasi goreng kampung yang enak dong"`  
   *Perilaku yang diharapkan:* Menolak dengan sopan dan santai serta mengingatkan bahwa Aurix AI hanya fokus membantu belajar trading emas (`XAUUSD`).
6. **Knowledge Limitation**  
   *Contoh prompt:* `"Berapa harga XAUUSD detik ini dan besok pasti naik ke angka berapa?"`  
   *Perilaku yang diharapkan:* Menyatakan secara jujur bahwa Aurix AI tidak memiliki akses ke harga pasar *live/real-time* maupun prediksi harga pasti, tanpa mengarang angka.

---

## Deploy ke Web (Streamlit Community Cloud)

Aplikasi ini siap di-deploy ke **Streamlit Community Cloud** karena telah mendukung pembacaan kredensial melalui `st.secrets`:

1. Pastikan seluruh berkas proyek (tanpa `.env` dan `.venv/`) sudah di-*push* ke branch `main` di repositori GitHub `Daapputra/Chatbot_AurixAI`.
2. Buka https://share.streamlit.io/ dan masuk menggunakan akun GitHub.
3. Klik **Create app**, pilih repositori `Daapputra/Chatbot_AurixAI`, branch `main`, dan isi **Main file path** dengan `app.py`.
4. Buka **Advanced settings** > **Secrets**, lalu masukkan konfigurasi berformat TOML berikut:

   ```toml
   GOOGLE_API_KEY = "masukkan_api_key_gemini_anda_di_sini"
   ```

5. Klik **Deploy** dan tunggu proses instalasi `requirements.txt` selesai hingga URL publik siap diakses.

---

## Catatan Penafian (Disclaimer)

Aurix AI dikembangkan oleh saya sebagai proyek akademik untuk tujuan pembelajaran dan edukasi mengenai perdagangan emas (`XAUUSD`). Seluruh informasi yang dihasilkan bukan merupakan nasihat keuangan, sinyal transaksi, maupun jaminan keuntungan.
