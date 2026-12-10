# Aurix AI

**Aplikasi Web Chatbot Edukasi Trading Emas (XAUUSD) Berbasis Retrieval-Augmented Generation (RAG)**

Aurix AI adalah aplikasi web chatbot edukatif yang dirancang khusus untuk membantu trader pemula hingga menengah memahami perdagangan emas (`XAUUSD`). Aplikasi ini berjalan di browser menggunakan antarmuka web **Streamlit**, dipadukan dengan orkestrasi **LangChain**, penyimpanan vektor **FAISS**, dan model bahasa **Google Gemini (`gemini-2.5-flash`)** agar setiap jawaban berlandaskan dokumen referensi di basis pengetahuan lokal.

---

## Fitur Utama

| Aspek | Deskripsi |
| :--- | :--- |
| **Fokus Domain XAUUSD** | Menangani topik seputar trading emas, analisis teknikal, fundamental, manajemen risiko, dan psikologi trading. Pertanyaan di luar domain keuangan dan trading akan ditolak secara terarah. |
| **Basis Pengetahuan Lokal (RAG)** | Membaca dokumen `.txt` dan `.pdf` dari direktori `data/`, memecahnya menjadi potongan teks, lalu menyimpannya ke dalam indeks vektor FAISS untuk pencarian konteks yang relevan. |
| **Kendali Halusinasi** | Menggunakan temperatur rendah (`0.3`) dan instruksi sistem ketat agar tidak mengarang data harga emas real-time atau informasi di luar basis pengetahuan. |
| **Klarifikasi Pertanyaan Ambigu** | Mengajukan pertanyaan lanjutan apabila maksud pengguna terlalu singkat atau bermakna ganda sebelum memberikan penjelasan. |
| **Konteks Multi-Turn & Disclaimer** | Menjaga kesinambungan percakapan dan menyertakan pengingat bahwa seluruh materi bersifat edukatif, bukan saran keuangan. |

---

## Arsitektur Sistem

```text
+-------------------+     +----------------------------+     +-------------------+
|  Dokumen Lokal    | --> | Text Splitter & Embeddings | --> |   FAISS Vector    |
|  (folder data/)   |     | (GoogleGenerativeAIEmbed.) |     |      Store        |
+-------------------+     +----------------------------+     +-------------------+
                                                                       |
                                                                       v
+-------------------+     +----------------------------+     +-------------------+
|  Antarmuka Chat   | <-- |  LLM: gemini-2.5-flash     | <-- |   Konteks RAG +   |
|    (Streamlit)    |     |    (temperature = 0.3)     |     |   System Prompt   |
+-------------------+     +----------------------------+     +-------------------+
```

---

## Basis Pengetahuan

Seluruh materi rujukan tersimpan di direktori `data/` dan mencakup topik berikut:

| Berkas | Topik Utama |
| :--- | :--- |
| `data/01_dasar_xauusd.txt` | Pengertian XAUUSD, mekanisme lot/pip/spread, korelasi dengan DXY, aset safe haven, dan sesi perdagangan London/New York. |
| `data/02_analisis_teknikal_ict.txt` | Pola candlestick, Support & Resistance, struktur pasar (HH/HL, LH/LL), serta konsep Smart Money / ICT. |
| `data/03_analisis_fundamental.txt` | Kebijakan suku bunga The Fed (FOMC), data inflasi (CPI), ketenagakerjaan (NFP), serta manajemen risiko saat berita berdampak tinggi. |
| `data/04_manajemen_risiko_psikologi.txt` | Stop Loss, Take Profit, Risk-to-Reward Ratio (RRR), position sizing (aturan 1%-2%), dan pengendalian emosi trading. |

---

## Teknologi yang Digunakan

- **Antarmuka Web**: `streamlit`
- **Framework AI & RAG**: `langchain`, `langchain-community`, `langchain-google-genai`
- **Model & Embedding**: Google Gemini (`gemini-2.5-flash` dan `GoogleGenerativeAIEmbeddings`)
- **Vector Database**: `faiss-cpu`
- **Document Loader**: `pypdf` dan `TextLoader`
- **Manajemen Environment**: `python-dotenv`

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
- API Key Google Gemini (bisa diperoleh melalui Google AI Studio)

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

Buat file `.env` di root proyek dan masukkan API key Gemini Anda:

```env
GOOGLE_API_KEY=masukkan_api_key_gemini_anda_di_sini
```

> **Catatan:** File `.env` sudah tercantum di dalam `.gitignore` sehingga tidak akan ikut terunggah ke repositori publik.

### 6. Jalankan Aplikasi Web Secara Lokal

```bash
streamlit run app.py
```

Aplikasi web akan terbuka secara otomatis di browser melalui alamat lokal Streamlit (umumnya `http://localhost:8501`).

---

## Deploy ke Web (Streamlit Community Cloud)

Karena menggunakan Streamlit dan sudah mendukung pembacaan `st.secrets`, aplikasi ini dapat di-deploy secara online agar bisa diakses melalui URL publik:

1. Push proyek ke repositori GitHub Anda (pastikan file `.env` tidak ikut terunggah).
2. Buka [Streamlit Community Cloud](https://share.streamlit.io/) dan login menggunakan akun GitHub.
3. Pilih **Create app** lalu hubungkan ke repositori `Daapputra/Chatbot_AurixAI`, pilih branch `main`, dan isi **Main file path** dengan `app.py`.
4. Buka menu **Advanced settings** > **Secrets**, lalu tambahkan konfigurasi berikut:

   ```toml
   GOOGLE_API_KEY = "masukkan_api_key_gemini_anda_di_sini"
   ```

5. Klik **Deploy** dan tunggu proses instalasi dependensi selesai hingga aplikasi web siap digunakan.

---

## Menambah Dokumen Pengetahuan

Untuk memperluas wawasan Aurix AI, cukup tambahkan file referensi baru berformat `.txt` atau `.pdf` ke dalam folder `data/`, lalu jalankan ulang aplikasi agar indeks vektor FAISS diperbarui.

---

## Catatan Penafian (Disclaimer)

Aurix AI dikembangkan semata-mata untuk tujuan pembelajaran dan edukasi mengenai perdagangan emas (`XAUUSD`). Seluruh informasi yang dihasilkan tidak merupakan nasihat keuangan, sinyal transaksi, maupun jaminan keuntungan. Keputusan investasi dan risiko perdagangan sepenuhnya menjadi tanggung jawab masing-masing pengguna.
