# Rencana: kalibrasi gait yang aman untuk klinik

## Sekarang (patch v3)
- [x] Tanpa kalibrasi, panjang langkah dan kecepatan = n/a (bukan angka tebakan)
- [x] Hapus nilai bawaan panjang tungkai 50 cm dan skala 0.5 / 1.0
- [x] Dashboard, CLI, dan laporan ikut disesuaikan
- [x] Tes

## Patch v4: keamanan hasil untuk pasien
- [x] Ukuran yang tidak terlihat atau tidak terukur = n/a (postur, gait)
- [x] ROM: sendi tidak bergerak tidak disebut terbatas; kiri/kanan tidak dicampur
- [x] Menu ROM hanya 5 gerakan yang bisa diukur kamera 2D
- [x] Laporan tanpa nama/usia bawaan
- [ ] Mode duduk: CVA tampak depan masih perkiraan kasar, ubah jadi n/a
- [ ] Aturan ICF berbasis jumlah repetisi dan kecepatan sudut perlu ditinjau fisioterapis

## Setelah push
- [ ] Cek tab Actions
- [ ] Bandingkan kecepatan jalan dengan 10-meter walk test
- [ ] Bandingkan sudut sendi dengan goniometer

## Ditunda
Pecah `dashboard.py`, deploy online.
