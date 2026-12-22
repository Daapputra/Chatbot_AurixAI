# Aurix AI

**Aplikasi Web Chatbot Edukasi Trading Emas (XAUUSD) Berbasis Retrieval-Augmented Generation (RAG)**

Aurix AI adalah proyek individu Ujian Akhir Semester (UAS) Sains Data berupa aplikasi web chatbot edukatif yang dirancang untuk membantu trader pemula hingga menengah memahami perdagangan emas (`XAUUSD`) dengan gaya bahasa santai dan mudah dipahami. Aplikasi ini dibangun menggunakan antarmuka web **Streamlit**, orkestrasi **LangChain**, penyimpanan vektor lokal **FAISS**, serta model **Google Gemini (`gemini-3.5-flash-lite` & `models/gemini-embedding-001`)**.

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
| **Fokus Domain XAUUSD** | Menangani topik seputar pasar emas global, analisis teknikal/indikator/ICT, berita fundamental, manajemen risiko, evaluasi jurnal, dan psikologi trading. Pertanyaan di luar domain keuangan ditolak secara sopan. |
| **Multi-Format Knowledge Base (RAG)** | Membaca dokumen teks/publikasi (`.txt`), dokumen `.pdf`, serta dataset terstruktur (`.csv`) dari direktori `data/`, memecahnya menjadi potongan teks (`chunk_size=1200`, `chunk_overlap=150`), dan mengindeksnya ke dalam FAISS. |
| **Kendali Halusinasi** | Menggunakan temperatur rendah (`0.3`) dan aturan sistem ketat agar tidak mengarang data harga emas *real-time* atau informasi di luar basis pengetahuan. |
| **Klarifikasi Pertanyaan Ambigu** | Mengajukan pertanyaan lanjutan apabila maksud pengguna terlalu singkat atau bermakna ganda sebelum memberikan penjelasan. |
| **Konteks Multi-Turn & Streaming** | Menjaga kesinambungan percakapan beruntun, menampilkan respons secara *streaming*, serta menyertakan pengingat bahwa seluruh materi bersifat edukatif (bukan sinyal atau saran keuangan). |

---

## Arsitektur Sistem

```text
+-----------------------+     +------------------------------+     +-------------------+
| Multi-Source Data     | --> |  Text Splitter & Embeddings  | --> |   FAISS Vector    |
| (.txt, .csv, .pdf)    |     | (models/gemini-embedding-001)|     |      Store        |
+-----------------------+     +------------------------------+     +-------------------+
                                                                             |
                                                                             v
+-----------------------+     +------------------------------+     +-------------------+
|    Antarmuka Chat     | <-- | LLM: gemini-3.5-flash-lite   | <-- |   Konteks RAG +   |
|      (Streamlit)      |     |      (temperature = 0.3)     |     |   System Prompt   |
+-----------------------+     +------------------------------+     +-------------------+
```

---

## Identifikasi Sumber Data (Data Source Identification)

Untuk memenuhi kebutuhan basis pengetahuan yang kredibel dan komprehensif, sumber informasi Aurix AI dikurasi dari gabungan **website resmi institusi pasar/bank sentral**, **artikel & publikasi edukasi finansial**, serta **dataset terstruktur (`.csv`)** (ditambah dukungan langsung untuk dokumen **`.pdf`** apabila ditambahkan ke folder `data/`):

| No | Berkas di `data/` | Kategori Sumber Data | Institusi / Referensi Sumber | Cakupan Materi & Data |
| :-: | :--- | :--- | :--- | :--- |
| 1 | `01_dasar_xauusd.txt` | Website Resmi & Publikasi Edukasi | World Gold Council, Investopedia, Babypips | Definisi XAUUSD, kontrak lot/pip/spread, korelasi DXY, *safe haven*, dan sesi London/New York. |
| 2 | `02_analisis_teknikal_ict.txt` | Artikel & Dokumentasi Edukasi | TradingView, Investopedia, Dokumentasi ICT | Pola *candlestick*, *Support & Resistance*, struktur pasar (HH/HL, LH/LL), *Liquidity Sweep*, MSS, FVG, *Order Block*. |
| 3 | `03_analisis_fundamental.txt` | Website Resmi Bank Sentral & Statistik | Federal Reserve (`federalreserve.gov`), BLS (`bls.gov`), Investopedia | Kebijakan suku bunga FOMC, data inflasi CPI, ketenagakerjaan NFP, dan mitigasi risiko saat *high-impact news*. |
| 4 | `04_manajemen_risiko_psikologi.txt` | Publikasi Edukasi Bursa & Ritel | CME Group, Investopedia, Babypips | *Stop Loss*, *Take Profit*, perhitungan RRR, aturan *position sizing* 1%–2%, *revenge trading*, dan FOMO. |
| 5 | `05_pasar_emas_global_wgc_lbma_cme.txt` | Website Resmi Institusi Pasar Emas | World Gold Council (`gold.org`), LBMA (`lbma.org.uk`), CME Group (`cmegroup.com`), U.S. Treasury | Perbedaan pasar Spot OTC LBMA vs Futures COMEX (`GC`/`MGC`), penawaran-permintaan emas global, korelasi *US 10Y Real Yield*, dan karakter 3 sesi pasar. |
| 6 | `06_indikator_teknikal_dan_multitimeframe.txt` | Artikel & Publikasi Edukasi Teknikal | TradingView Knowledge Base, Babypips, Investopedia | SMA/EMA (20, 50, 200), RSI & *Divergence*, Fibonacci Retracement & zona OTE (*Premium/Discount*), ATR, Bollinger Bands, dan *Multi-Timeframe Analysis*. |
| 7 | `07_trading_plan_jurnal_dan_evaluasi_kinerja.txt` | Publikasi Evaluasi Kuantitatif Trading | CME Group Education, Investopedia, Babypips | Komponen *Trading Plan*, struktur *Trading Journal*, rumus *Win Rate*, *Expectancy*, *Profit Factor*, *Maximum Drawdown*, dan kesalahan umum pemula. |
| 8 | `08_dataset_indikator_makro_xauusd.csv` | **Dataset Terstruktur (CSV)** | Federal Reserve, BLS, BEA, ISM, U.S. Census Bureau, ICE, WGC | Dataset 12 indikator makroekonomi & pasar utama, lembaga penerbit, jadwal rilis, efek aktual tinggi/rendah terhadap XAUUSD, serta panduan mitigasi risiko. |
| 9 | `09_dataset_simulasi_position_sizing_xauusd.csv` | **Dataset Terstruktur (CSV)** | Standar Kuantitatif Manajemen Risiko Ritel (CME / Babypips) | Dataset 18 skenario simulasi modal (`$100`–`$10.000`), risiko (`1%`–`2%`), jarak SL (`100`–`1.000` poin), ukuran lot maksimal, dan proyeksi TP RRR `1:2` & `1:3`. |

> **Dukungan Ekstensi Tambahan (`.pdf`, `.txt`, `.csv`)**: Fungsi `build_vector_store()` pada `app.py` telah dilengkapi `TextLoader`, `PyPDFLoader`, dan `CSVLoader` sehingga berkas PDF, teks, maupun dataset CSV tambahan yang dimasukkan ke folder `data/` akan otomatis terindeks ke dalam FAISS saat aplikasi dijalankan.

---

## Teknologi yang Digunakan

- **Bahasa Pemrograman**: Python 3.10+
- **Antarmuka Web**: `streamlit`
- **Framework AI & RAG**: `langchain`, `langchain-core`, `langchain-community`, `langchain-text-splitters`, `langchain-google-genai`
- **Model LLM & Embedding**: Google Gemini (`gemini-3.5-flash-lite` dan `models/gemini-embedding-001`)
- **Vector Database**: `faiss-cpu`
- **Document & Dataset Loader**: `TextLoader`, `PyPDFLoader` (`pypdf`), dan `CSVLoader`
- **Manajemen Environment**: `python-dotenv` & `st.secrets`

---

## Struktur Proyek

```text
Chatbot_AurixAI/
|-- .streamlit/
|   `-- config.toml
|-- data/
|   |-- 01_dasar_xauusd.txt
|   |-- 02_analisis_teknikal_ict.txt
|   |-- 03_analisis_fundamental.txt
|   |-- 04_manajemen_risiko_psikologi.txt
|   |-- 05_pasar_emas_global_wgc_lbma_cme.txt
|   |-- 06_indikator_teknikal_dan_multitimeframe.txt
|   |-- 07_trading_plan_jurnal_dan_evaluasi_kinerja.txt
|   |-- 08_dataset_indikator_makro_xauusd.csv
|   `-- 09_dataset_simulasi_position_sizing_xauusd.csv
|-- logo/
|   |-- logo AI di jawaban.png
|   `-- logo AI utama.png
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
   *Contoh prompt:* `"Apa bedanya pasar emas LBMA dengan COMEX, dan kenapa yield obligasi US10Y ngaruh ke XAUUSD?"`  
   *Perilaku yang diharapkan:* Menjelaskan perbedaan Spot OTC LBMA vs Futures COMEX (`GC`/`MGC`) serta korelasi terbalik *Real Yield* obligasi AS terhadap emas sesuai `05_pasar_emas_global_wgc_lbma_cme.txt`.
2. **Contextual Question**  
   *Contoh prompt:* `"Modal aku $1.000, mau batas risiko 1% per transaksi dengan jarak Stop Loss $5 (500 poin). Berapa lot maksimal yang aman dan berapa potensi profitnya kalau pakai RRR 1:3?"`  
   *Perilaku yang diharapkan:* Menghitung secara bertahap (risiko 1% = \$10, lot maksimal = `0,02 lot`, jarak TP RRR 1:3 = \$15 atau 1.500 poin dengan potensi profit \$30) sesuai materi dan dataset `09_dataset_simulasi_position_sizing_xauusd.csv`.
3. **Multi-turn Conversation (3 Putaran)**  
   - *Turn 1:* `"Jelasin dong apa itu Core PCE dan bedanya sama CPI buat XAUUSD?"`  
   - *Turn 2:* `"Kalau angkanya keluar lebih tinggi dari perkiraan efeknya gimana?"`  
   - *Turn 3:* `"Terus gimana cara jaga risiko kita pas berita itu mau rilis?"`  
   *Perilaku yang diharapkan:* Menjaga konteks pembahasan indikator inflasi AS dari putaran pertama hingga ketiga secara berkesinambungan.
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
