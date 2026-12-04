# 🏥 AI'm Physio

Platform analisis fisioterapi berbasis AI lokal (**100% tanpa API key berbayar**) menggunakan **MediaPipe Pose Landmarker (Tasks API ≥ 0.10)**, **OpenCV**, **Streamlit**, dan **Local LLM (Ollama `llama3` dengan template fallback otomatis)**.

Mendukung tiga domain asesmen klinis secara otomatis maupun *real-time* melalui webcam:
1. **🖼️ Posture Analysis** — kemiringan bahu (*shoulder tilt*), kepala (*head tilt*), panggul (*pelvic tilt*), *spinal alignment* (`straight` / `slouch` / `hyperextension`), dan skor asimetri lengan.
2. **🏋️ Movement / ROM Analysis** — perhitungan sudut sendi (`knee`, `hip`, `elbow`, `shoulder`), *Range of Motion* (ROM), hitung repetisi otomatis, dan kecepatan sudut puncak (*peak angular velocity*).
3. **🚶 Gait Analysis** — *stride length* (cm), *cadence* (langkah/menit), kecepatan jalan (cm/detik), *stance ratio*, *step symmetry*, serta sudut fleksi lutut & pinggul puncak.

---

## 📂 Struktur Proyek

```text
~/physio-ai/
├── src/
│   ├── dashboard.py            # Dashboard utama Streamlit (Upload, GDrive, Webcam Live)
│   ├── cli.py                  # CLI entry point (posture, movement, gait, webcam)
│   ├── analysis/
│   │   ├── posture.py          # Analisis postur (IMAGE & VIDEO/live frame mode)
│   │   ├── movement.py         # Analisis gerakan sendi, ROM, repetisi & kecepatan
│   │   └── gait.py             # Analisis siklus jalan (stride, cadence, symmetry)
│   ├── reports/
│   │   └── generator.py        # Generator laporan klinis (Ollama llama3 + fallback template)
│   └── data/
│       └── gait_contract.json  # Skema kontrak data M4 ↔ Armbian (ICF/HAL)
├── models/mediapipe/
│   └── pose_landmarker_heavy.task  # Model MediaPipe Pose Landmarker (lokal)
├── scripts/
│   ├── analyze_gait.py         # Batch ekstraksi landmark CSV + preview frame
│   └── plot_rom.py             # Visualisasi komparasi ROM Pre vs Post intervensi
├── tests/                      # Unit & integration tests (termasuk Streamlit AppTest)
├── app.py                      # FastAPI web endpoint alternatif
├── analyzer.py                 # Engine ekstraksi CSV/JSON untuk pipeline batch
├── gdrive_pipeline.py          # Pipeline Google Drive via Samba mount
├── drive_bridge.py             # Hybrid pipeline M4 ↔ Armbian via SCP
├── Makefile                    # Shortcut perintah operasional
└── requirements.txt            # Daftar dependensi Python
```

---

## 🚀 Instalasi & Persiapan

1. **Aktifkan *virtual environment* & pasang dependensi:**
   ```bash
   cd ~/physio-ai
   source venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Pastikan model MediaPipe tersedia:**
   File model lokal berada di `models/mediapipe/pose_landmarker_heavy.task` (~29 MB).

3. **(Opsional) Aktifkan Local LLM untuk AI Report naratif:**
   Jika [Ollama](https://ollama.com) terpasang dengan model `llama3` (`ollama pull llama3`), generator laporan otomatis menyusun narasi klinis Bahasa Indonesia menggunakan LLM lokal. Jika Ollama tidak aktif, sistem otomatis beralih ke **laporan template klinis terstruktur** tanpa error atau jeda tunggu.

---

## 🖥️ Menjalankan Dashboard Streamlit

Jalankan menggunakan `Makefile` atau langsung via `streamlit`:

```bash
make dashboard
# atau:
source venv/bin/activate && streamlit run src/dashboard.py
```

### Mode Input pada Dashboard

| Sumber Input | Cara Kerja |
| :--- | :--- |
| **📁 Upload File** | Unggah foto (`.jpg`, `.png`) atau video (`.mp4`, `.mov`, `.avi`). Sistem otomatis mendeteksi: **Foto → Posture**, **Video < 15 detik → Movement**, **Video ≥ 15 detik → Gait**. |
| **☁️ Google Drive URL** | Tempel *share link* Google Drive (`Anyone with the link`), unduh otomatis dengan deteksi tipe media, lalu analisis. |
| **📷 Webcam Live** | Analisis *real-time* dengan *skeleton overlay* & metrik langsung untuk mode **Posture**, **Movement** (`knee`, `hip`, `elbow`, `shoulder`), dan **Gait** (dengan kalibrasi `cm/pixel`). |

### Tips Webcam Live & Performa
- **Pengaturan Sidebar:** Atur **Target Stream FPS** (default `15 FPS`), **Interval Inferensi MediaPipe** (default `150 ms`), dan **Resolusi Stream** (`480px` / `640px` / `960px`) sesuai kemampuan perangkat.
- **Izin Kamera macOS:** Jika webcam lokal diblokir OS, buka *System Settings → Privacy & Security → Camera* dan izinkan aplikasi Terminal/IDE, atau centang opsi **"Gunakan Browser Snapshot Camera"** langsung di dashboard.

---

## ⚡ Optimasi Performa yang Diterapkan

- **Resource Caching (`@st.cache_resource`):** Model `PoseLandmarker` untuk Posture, Movement, dan Gait hanya dimuat satu kali ke memori per sesi server (menghemat ~60 MB RAM dan ~2 detik waktu kompilasi XNNPACK di setiap interaksi UI).
- **Lazy Landmarker Initialization:** `PostureAnalyzer` memuat *graph* `IMAGE` atau `VIDEO` sesuai kebutuhan pemakaian saja, disertai manajemen *monotonic timestamp* agar instans *cached* aman dipakai berulang kali.
- **Data Memoization (`@st.cache_data`):** Hasil analisis file (berbasis *hash* SHA-256), unduhan Google Drive, dan laporan AI disimpan di *cache* sehingga perubahan nama pasien atau interaksi tombol tidak memicu pemrosesan ulang video.
- **Adaptive Frame & UI Throttling (`FrameThrottler`):** Membatasi laju *frame capture*, frekuensi inferensi MediaPipe berbasis *wall-clock*, *downscaling* frame sebelum inferensi, pengosongan antrean kamera (`CAP_PROP_BUFFERSIZE = 1`), pengiriman gambar berformat `JPEG`, serta pembatasan frekuensi pembaruan metrik DOM Streamlit.

---

## 🛠️ Penggunaan CLI & Pipeline Batch

### CLI (`src/cli.py`)
```bash
source venv/bin/activate

# Analisis postur dari gambar
python -m src.cli analyze-posture foto_pasien.jpg

# Analisis gerakan sendi dari video
python -m src.cli analyze-movement latihan_lutut.mp4 --joint knee

# Analisis gait dari video side-view
python -m src.cli analyze-gait jalan_samping.mp4 --scale 0.5

# Webcam live via jendela OpenCV lokal
python -m src.cli webcam --camera 0
```

### Batch Script & Grafik Pre/Post (`scripts/`)
```bash
# Ekstrak landmark CSV + gambar preview dari video
source venv/bin/activate && python scripts/analyze_gait.py --video data/raw/pasien1.mp4

# Plot perbandingan ROM Pre vs Post intervensi
source venv/bin/activate && python scripts/plot_rom.py --pre pre.csv --post post.csv --out reports/rom_pre_post.png
```

---

## 📊 Parameter Klinis yang Dihitung

- **Posture:** `shoulder_tilt_deg` (normal ≤ 5°), `head_tilt_deg` (normal ≤ 10°), `pelvic_tilt_deg`, `spinal_alignment`, `asymmetry_score`.
- **Movement:** `joint_angles`, `range_of_motion` (°), `min_angle` (°), `peak_angle` (°), `rep_count`, `peak_velocity` (°/s).
- **Gait:** `stride_length_cm` (normal dewasa 100–150 cm), `cadence_steps_per_min` (normal 90–120 spm), `velocity_cm_per_s` (normal 80–150 cm/s), `stance_ratio`, `step_symmetry` (ambang simetris ≥ 0.80), `knee_flexion_deg`, `hip_flexion_deg`.

---

## 🧪 Pengujian (Testing)

Jalankan seluruh *unit test* dan *integration test* (mencakup modul biomekanika, throttling, caching, laporan AI, dan simulasi Streamlit Webcam Live untuk ketiga mode):

```bash
make test
# atau:
./venv/bin/python -m unittest discover -s tests -v
```
