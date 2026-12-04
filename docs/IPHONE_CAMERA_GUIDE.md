# iPhone Camera Guide — AI'm Physio

Dashboard: `venv/bin/streamlit run src/dashboard.py` → pilih **📷 Webcam Live**.
Ada 3 jalur; pilih sesuai kebutuhan.

| Jalur | Live? | Latensi | Setup | Kapan dipakai |
|---|---|---|---|---|
| A. Continuity Camera (Mac ↔ iPhone) | ✅ | rendah | termudah | **Default** |
| B. iPhone sebagai IP camera (RTSP/MJPEG) | ✅ | sedang | app pihak ketiga | iPhone jauh dari Mac / bukan ekosistem Apple ID yang sama |
| C. Safari iPhone → dashboard (snapshot) | ❌ per-foto | – | perlu HTTPS | cadangan |

## A. Continuity Camera (disarankan)

Syarat: macOS 13+, iOS 16+, Apple ID sama di Mac & iPhone, Wi-Fi + Bluetooth aktif (atau kabel USB).

1. iPhone di tripod, **landscape**, kamera belakang ke subjek, jarak 2–3 m, kepala–kaki terlihat.
2. *System Settings → Privacy & Security → Camera* → aktifkan untuk Terminal/iTerm.
3. Sidebar dashboard → **Kamera lokal / iPhone (Continuity)** → klik **🔍 Scan kamera**.
4. Pilih *Device Index* yang thumbnail-nya dari iPhone (urutan bisa berubah saat iPhone dekat/jauh).
5. Ragu perangkat mana: `system_profiler SPCameraDataType | grep -i -A2 iphone`.
6. Klik **▶️ Start**.

Troubleshooting: iPhone tidak muncul → buka kunci layar, dekatkan, toggle Bluetooth, atau colok kabel. Gambar miring → **Rotasi frame**.

## B. Opsi B: iPhone sebagai kamera virtual → **Kamera Lokal** (AVFoundation)

### Opsi B-1: EpocCam / Camo (Rekomendasi - sesuai pilihan user)
> **PENTING:** App virtual-camera (EpocCam, Camo) muncul sebagai **Kamera Lokal** di Mac (device index), BUKAN lewat Stream URL. Setelah install + koneksi, gunakan jalur sidebar **"Kamera lokal / iPhone (Continuity)"** + tombol **🔍 Scan kamera**, lalu pilih device index EpocCam.

1. **iPhone**: Install [EpocCam](https://www.cameratrade.com/products/epoccam) (App Store)
2. **Mac**: Download client EpocCam dari https://www.cameratrade.com/epoccam
3. **Koneksi**:
   - **USB (low latency, recommended)**: Colok kabel USB iPhone→Mac, buka EpocCam app di iPhone, pilih mode USB
   - **Wi-Fi**: Pastikan Mac + iPhone di Wi-Fi network yang sama, buka EpocCam app, app auto-detect Mac
4. EpocCam muncul sebagai device camera baru di Mac
5. Sidebar dashboard → **Kamera lokal / iPhone (Continuity)** → **🔍 Scan kamera** → pilih thumbnail EpocCam
6. Portrait? Atur **Rotasi frame** 90/270

Troubleshooting EpocCam:
- EpocCam tidak muncul di scan → periksa app client Mac berjalan; `system_profiler SPCameraDataType | grep -i -A2 epoc`
- Gambar miring / orientation → **Rotasi frame** 90/270
- Latency / putus-putus Wi-Fi → pakai USB
- Gambar pecah → set resolusi iPhone 720p/1080p

### Opsi B-2: App stream RTSP/MJPEG (Larix Broadcaster, IP Camera Lite, dll)
App ini menyediakan endpoint stream URL (beda dari virtual-camera di atas):
1. Pasang app penyaji stream di iPhone. Mac & iPhone di Wi-Fi yang sama (hindari guest Wi-Fi dengan client isolation).
2. Nyalakan server di app, catat URL, mis. `rtsp://192.168.1.20:8554/live` atau `http://192.168.1.20:8080/video`. Format URL berbeda per app - cek dokumentasinya.
3. Tes dulu di VLC / `ffplay <URL>`.
4. Sidebar → **iPhone via Stream URL** → tempel URL → **▶️ Start**.
5. Portrait? Atur **Rotasi frame** 90/270.

Catatan:
- Hanya `rtsp://`, `rtsps://`, `http://`, `https://` diterima (`file:` dan protokol ffmpeg lain diblok).
- Pakai 720p/30fps; frame tetap di-downscale ke 480–960 px sebelum inferensi, 4K hanya menambah latensi.
- URL yang berisi password jangan di-commit/di-screenshot.

## C. Safari iPhone → dashboard (snapshot)

Safari hanya mengizinkan kamera di **HTTPS** (atau localhost): `http://<ip-mac>:8501` dari iPhone tidak bisa membuka kamera.

1. Buat URL HTTPS privat, mis. Tailscale: `tailscale serve --bg 8501`.
2. Jalankan `streamlit run src/dashboard.py --server.address 127.0.0.1` (biarkan proxy yang mengekspos; jangan `0.0.0.0` tanpa autentikasi — dashboard memuat data pasien).
3. Safari iPhone → URL tadi → Webcam Live → centang **Browser Snapshot Camera** → *Take photo*.
4. Tunnel publik (mis. cloudflared quick tunnel) = siapa pun yang punya URL bisa akses; matikan setelah selesai.

## Tips akurasi

- Kamera setinggi pinggang–dada, sejajar tanah, iPhone tidak digerakkan.
- **Frontal view** → ukur *lateral tilt*; **side view** (bahu menyempit) → *flexion/extension*. Satu kamera tidak mengukur keduanya sekaligus.
- Pakaian ketat, latar polos, cahaya merata.
- Jangan mirror gambar sebelum inferensi; label **L/R** mengikuti sisi anatomis subjek (L subjek tampil di sisi kanan layar bila kamera tidak di-mirror).
