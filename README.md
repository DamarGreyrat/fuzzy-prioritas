# Perbandingan Fuzzy Mamdani, Sugeno, dan Tsukamoto untuk Prioritas Penanganan Permasalahan Layanan Akademik Mahasiswa

Repositori ini berisi kode sumber (lampiran) untuk penelitian perbandingan tiga metode sistem inferensi fuzzy — **Mamdani**, **Sugeno (orde-0)**, dan **Tsukamoto** — dalam menentukan prioritas penanganan permasalahan layanan akademik mahasiswa.

## Struktur Repositori

- `fuzzy_prioritas(fiks).py` — Skrip utama berisi seluruh alur pengolahan data kuesioner, pembentukan fungsi keanggotaan dan 27 aturan fuzzy, inferensi ketiga metode, evaluasi, uji stabilitas & sensitivitas, validasi pakar, visualisasi grafik, hingga ekspor hasil ke Excel.

## Ringkasan Model Fuzzy

- **Variabel Masukan (3 input):**
  1. **Urgensi** — skala Likert `1–5` (Rendah, Sedang, Tinggi)
  2. **Dampak** — skala Likert `1–5` (Rendah, Sedang, Tinggi)
  3. **% Mahasiswa Terdampak** — rentang `0–100%` (Rendah, Sedang, Tinggi)
- **Variabel Keluaran (1 output):**
  - **Skor Prioritas** — rentang `0–100`
- **Basis Aturan:** $3^3 = 27$ aturan yang dibentuk dari bobot utama `(Urgensi = 0,375; Dampak = 0,225; % Terdampak = 0,40)` dengan ambang indeks berbobot `2/3` dan `4/3`.
- **Permasalahan Layanan Akademik yang Dianalisis:**
  1. Gangguan SIA (*Gangguan sistem informasi akademik*)
  2. Transparansi Nilai (*Kurangnya transparansi dan kejelasan penilaian akademik*)
  3. Jadwal Kuliah (*Permasalahan pengelolaan jadwal perkuliahan*)
  4. Info Lokasi Ruang (*Kurangnya informasi lokasi ruangan dan bagian layanan akademik*)

## Prasyarat

Python 3.9+ dengan pustaka berikut:

```bash
pip install numpy pandas matplotlib seaborn scipy openpyxl
```

## Format Data Masukan

Skrip membaca file Excel dengan nama default `Kuisioner_Fuzzy_Jawaban_1.xlsx` (dapat diubah melalui variabel `FILE_PATH` pada Blok 1). File data mentah responden tidak disertakan di repositori ini.

Struktur kolom yang dibaca skrip (indeks mulai dari `0`):

| Indeks Kolom | Isi |
| :---: | :--- |
| `0–3` | Metadata/identitas responden (tidak digunakan dalam perhitungan) |
| `4, 5, 6` | **Gangguan SIA** — pernah mengalami (`YA`/`TIDAK`), urgensi (`1–5`), dampak (`1–5`) |
| `7, 8, 9` | **Transparansi Nilai** — pernah mengalami, urgensi, dampak |
| `10, 11, 12` | **Jadwal Kuliah** — pernah mengalami, urgensi, dampak |
| `13, 14, 15` | **Info Lokasi Ruang** — pernah mengalami, urgensi, dampak |
| `16` | Pilihan permasalahan yang paling perlu diprioritaskan (teks sesuai 4 opsi di atas) |

> Nilai urgensi dan dampak mendukung format seperti `"4 (Tinggi)"` maupun angka langsung (`4`). Hanya responden yang menjawab `YA` pada suatu masalah yang dihitung rata-rata urgensi dan dampaknya.

## Cara Menjalankan

### 1. Menjalankan secara Lokal

Letakkan file `Kuisioner_Fuzzy_Jawaban_1.xlsx` di direktori yang sama dengan skrip, lalu jalankan:

```bash
python "fuzzy_prioritas(fiks).py"
```

### 2. Menjalankan di Google Colab / Jupyter / VS Code

Skrip sudah dibagi menjadi 19 sel menggunakan penanda `# %%` sehingga dapat dijalankan per blok. Jika dijalankan di **Google Colab** dan file `Kuisioner_Fuzzy_Jawaban_1.xlsx` belum tersedia, skrip akan otomatis memunculkan dialog unggah file (`google.colab.files.upload()`).

## Ringkasan Alur Analisis dalam Skrip

| Blok | Tahapan |
| :---: | :--- |
| **1–3** | Impor pustaka, pengaturan bobot & data validasi pakar, pemuatan data kuesioner, dan ringkasan per masalah |
| **4–7** | Semesta pembicaraan, fungsi keanggotaan (trapesium & segitiga), 27 basis aturan, visualisasi MF, serta mesin inferensi Mamdani (MIN-MAX + centroid trapesium), Sugeno orde-0 (`Z = [25, 50, 85]`), dan Tsukamoto (kurva monotonik) |
| **8–10** | Perhitungan skor & peringkat **Pendekatan A** (rata-rata per masalah) dan **Pendekatan B** (per responden lalu dirata-rata), serta evaluasi korelasi Spearman & Kendall terhadap pilihan responden dan urutan pakar |
| **11** | Visualisasi perbandingan skor vs suara responden, titik defuzzifikasi, dan permukaan kendali 3D Mamdani |
| **12–15** | Uji sensitivitas bobot (4 skenario), penetapan tingkat prioritas konsensus, pengukuran kecepatan komputasi (median 30 ulangan), dan tabel ringkasan perbandingan 3 metode |
| **16** | Uji stabilitas peringkat terhadap bobot aturan, bootstrap `500x` atas responden (`seed = 42`), serta uji Friedman dan post-hoc Wilcoxon (koreksi Bonferroni) |
| **17** | Perbandingan varian defuzzifikasi Mamdani (`Centroid`, `Bisector`, `MOM`, `SOM`, `LOM`) |
| **18** | Validasi pakar: perbandingan bobot faktor, kewajaran 6 kombinasi aturan, dan korelasi peringkat pakar, mahasiswa, Model A, serta Model B |
| **19** | Ekspor seluruh tabel hasil ke Excel |

## Keluaran yang Dihasilkan

Setelah skrip selesai dijalankan, akan dihasilkan file berikut di direktori kerja:

- **`Hasil_Komparasi_Fuzzy.xlsx`** — Berisi 16 *sheet* hasil analisis (`Data_Masukan`, `Rule_Base_27`, `A_Skor_per_Masalah`, `B_Skor_per_Responden`, `Evaluasi`, `Tingkat_Prioritas`, `Perbandingan_Metode`, `Kecepatan`, `Sensitivitas`, `Stabilitas_Bobot`, `Bootstrap`, `Uji_Wilcoxon`, `Varian_Defuzzifikasi`, `Validasi_Bobot_Pakar`, `Validasi_Aturan_Pakar`, `Peringkat_vs_Pakar`).
- **`grafik_1_MF.png`** — Grafik fungsi keanggotaan masukan dan keluaran.
- **`grafik_2_skor_vs_suara.png`** — Perbandingan skor prioritas ketiga metode terhadap suara pilihan responden.
- **`grafik_3_defuzzifikasi.png`** — Kurva agregasi Mamdani dan perbandingan titik defuzzifikasi ketiga metode.
- **`grafik_4_permukaan_mamdani.png`** — Permukaan kendali 3D Mamdani pada `% Terdampak = 98%`.
