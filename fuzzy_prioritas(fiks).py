# =====================================================================
# PERBANDINGAN FUZZY MAMDANI, SUGENO, TSUKAMOTO
# Prioritas Penanganan Permasalahan Layanan Akademik Mahasiswa
# 3 Input : Urgensi (1-5), Dampak (1-5), % Mahasiswa Terdampak (0-100)
# Output  : Skor Prioritas (0-100)
# Hanya butuh: pandas, numpy, matplotlib, seaborn, scipy, openpyxl
# Tempel per blok (# %%) di Colab/Jupyter, atau jalankan sekaligus.
# =====================================================================

# %% BLOK 1 - Impor & pengaturan
import os, re, itertools
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import spearmanr, kendalltau

# >>> GANTI jika nama/lokasi file berbeda <<<
FILE_PATH = "Kuisioner_Fuzzy_Jawaban_1.xlsx"

# Bobot pembentuk aturan (Urgensi, Dampak, % Terdampak) -> jumlah = 1
# Dari alokasi 100 poin oleh seorang staf Bagian Akademik dan Kehumasan: (37,5 ; 22,5 ; 40) / 100
BOBOT = [0.375, 0.225, 0.40]
BOBOT_PEMBANDING = [0.40, 0.40, 0.20]     # salah satu skenario pembanding sensitivitas bobot
# Ambang indeks berbobot (0..2): rentang dibagi tiga sama besar
AMBANG_RENDAH, AMBANG_TINGGI = 2/3, 4/3

# Data validasi pakar (1 staf bagian layanan akademik perguruan tinggi; Subbab 2.2 & 3.5)
POIN_PAKAR = {"Urgensi": 38, "Dampak": 22, "% Terdampak": 40}
BOBOT_PAKAR = [0.38, 0.22, 0.40]
URUTAN_PAKAR = {   # Bagian C: peringkat 1 (paling perlu ditangani lebih dulu) s.d. 4
    "Gangguan SIA": 1,
    "Jadwal Kuliah": 2,
    "Info Lokasi Ruang": 3,
    "Transparansi Nilai": 4,
}
UJI_ATURAN_PAKAR = [   # Bagian B: 6 kombinasi masukan (Urgensi, Dampak, % Terdampak, Pilihan Pakar)
    ("Tinggi", "Tinggi", "Tinggi", "Tinggi"),
    ("Sedang", "Tinggi", "Tinggi", "Tinggi"),
    ("Tinggi", "Rendah", "Rendah", "Sedang"),
    ("Rendah", "Tinggi", "Tinggi", "Sedang"),
    ("Sedang", "Sedang", "Sedang", "Rendah"),
    ("Rendah", "Sedang", "Rendah", "Rendah"),
]

# Colab: jika file belum ada, tampilkan dialog upload
if not os.path.exists(FILE_PATH):
    try:
        from google.colab import files
        up = files.upload()
        FILE_PATH = list(up.keys())[0]
    except ImportError:
        raise FileNotFoundError(f"File '{FILE_PATH}' tidak ditemukan. Ubah FILE_PATH.")

# %% BLOK 2 - Muat data & ubah ke format panjang (1 baris = 1 responden x 1 masalah)
raw = pd.read_excel(FILE_PATH)
print("Dimensi data mentah:", raw.shape)

N_RESP = len(raw)
MASALAH = [
    # (nama ringkas, kolom 'pernah mengalami', kolom urgensi, kolom dampak, teks jawaban prioritas)
    ("Gangguan SIA",       4, 5, 6,  "Gangguan sistem informasi akademik"),
    ("Transparansi Nilai", 7, 8, 9,  "Kurangnya transparansi dan kejelasan penilaian akademik"),
    ("Jadwal Kuliah",      10, 11, 12, "Permasalahan pengelolaan jadwal perkuliahan"),
    ("Info Lokasi Ruang",  13, 14, 15, "Kurangnya informasi lokasi ruangan dan bagian layanan akademik"),
]
KOL_PILIHAN = raw.columns[16]  # "permasalahan mana yang paling perlu diprioritaskan"

def angka(x):
    """'4 (Tinggi)' -> 4"""
    m = re.match(r"\s*(\d)", str(x))
    return int(m.group(1)) if m else np.nan

baris = []
for nama, ka, ku, kd, _ in MASALAH:
    for i in range(N_RESP):
        baris.append({
            "responden": i + 1,
            "masalah": nama,
            "mengalami": str(raw.iloc[i, ka]).strip().upper(),
            "urgensi": angka(raw.iloc[i, ku]),
            "dampak": angka(raw.iloc[i, kd]),
        })
long_df = pd.DataFrame(baris)

# Input ke-3: % mahasiswa terdampak = (jumlah menjawab YA / total responden) x 100
persen = (long_df.groupby("masalah")["mengalami"]
          .apply(lambda s: (s == "YA").mean() * 100))
long_df["pct_terdampak"] = long_df["masalah"].map(persen)

# Hanya responden yang mengalami masalah (YA) dipakai untuk menilai urgensi & dampak
valid = long_df[long_df["mengalami"] == "YA"].dropna(subset=["urgensi", "dampak"]).copy()
print("Baris valid:", len(valid), "dari", len(long_df))

# %% BLOK 3 - Ringkasan per masalah (data masukan sistem fuzzy) + pembanding (suara responden)
ringkas = (valid.groupby("masalah")
           .agg(urgensi=("urgensi", "mean"), dampak=("dampak", "mean"),
                n_terdampak=("responden", "count"))
           .reindex([m[0] for m in MASALAH]))
ringkas["pct_terdampak"] = ringkas.index.map(persen)

suara = {m[0]: int((raw[KOL_PILIHAN].astype(str).str.strip() == m[4]).sum()) for m in MASALAH}
ringkas["suara_prioritas"] = pd.Series(suara)
print("\n=== DATA MASUKAN PER MASALAH ===")
print(ringkas.round(2).to_string())
print("Total suara prioritas:", sum(suara.values()), "(harus =", N_RESP, ")")

# %% BLOK 4 - Semesta & fungsi keanggotaan (MF)
U_LIK = np.linspace(1, 5, 401)      # urgensi & dampak
U_PCT = np.linspace(0, 100, 1001)   # % terdampak
U_OUT = np.linspace(0, 100, 1001)   # skor prioritas
KATS = ["Rendah", "Sedang", "Tinggi"]

def trimf(x, a, b, c):
    x = np.asarray(x, float)
    kiri = np.where(b > a, (x - a) / (b - a + 1e-12), (x >= b).astype(float))
    kanan = np.where(c > b, (c - x) / (c - b + 1e-12), (x <= b).astype(float))
    return np.clip(np.minimum(kiri, kanan), 0, 1)

def trapmf(x, a, b, c, d):
    x = np.asarray(x, float)
    kiri = np.where(b > a, (x - a) / (b - a + 1e-12), (x >= b).astype(float))
    kanan = np.where(d > c, (d - x) / (d - c + 1e-12), (x <= c).astype(float))
    return np.clip(np.minimum(np.minimum(kiri, 1.0), kanan), 0, 1)

def mf_likert(x):   # skala 1-5
    return [trapmf(x, 1, 1, 2, 3), trimf(x, 2, 3, 4), trapmf(x, 3, 4, 5, 5)]

def mf_persen(x):   # 0-100 %
    return [trapmf(x, 0, 0, 25, 50), trimf(x, 25, 50, 75), trapmf(x, 50, 75, 100, 100)]

# MF output (Mamdani)
MF_OUT = [trapmf(U_OUT, 0, 0, 25, 45), trimf(U_OUT, 30, 50, 70), trapmf(U_OUT, 55, 75, 100, 100)]
# Konstanta Sugeno orde-0
SUGENO_Z = [25.0, 50.0, 85.0]

# %% BLOK 5 - Basis aturan (3^3 = 27 aturan)
RULES = {}
rows = []
for idx in itertools.product(range(3), repeat=3):
    indeks = sum(l * w for l, w in zip(idx, BOBOT))      # 0.0 .. 2.0
    k = 0 if indeks < AMBANG_RENDAH else (1 if indeks <= AMBANG_TINGGI else 2)
    RULES[idx] = k
    rows.append({"Rule": f"R{len(rows)+1:02d}", "Urgensi": KATS[idx[0]],
                 "Dampak": KATS[idx[1]], "% Terdampak": KATS[idx[2]], "Prioritas": KATS[k]})
rule_df = pd.DataFrame(rows)
print("\nTotal aturan:", len(rule_df))
print(rule_df["Prioritas"].value_counts().to_string())

# %% BLOK 6 - Visualisasi MF
fig, ax = plt.subplots(1, 3, figsize=(16, 4))
for c, lab in zip(mf_likert(U_LIK), KATS): ax[0].plot(U_LIK, c, lw=2, label=lab)
ax[0].set(title="MF Urgensi & Dampak (1-5)", xlabel="Skor", ylabel="μ")
for c, lab in zip(mf_persen(U_PCT), KATS): ax[1].plot(U_PCT, c, lw=2, label=lab)
ax[1].set(title="MF % Mahasiswa Terdampak", xlabel="%", ylabel="μ")
for c, lab in zip(MF_OUT, KATS): ax[2].plot(U_OUT, c, lw=2, label=lab)
ax[2].set(title="MF Output Prioritas (Mamdani)", xlabel="Skor (0-100)", ylabel="μ")
for a in ax: a.legend(); a.grid(alpha=.3)
plt.tight_layout(); plt.savefig("grafik_1_MF.png", dpi=150); plt.show()

# %% BLOK 7 - Fuzzifikasi & tiga mesin inferensi
def fuzzifikasi(u, d, p):
    mu_u = [float(np.interp(np.clip(u, 1, 5), U_LIK, c)) for c in mf_likert(U_LIK)]
    mu_d = [float(np.interp(np.clip(d, 1, 5), U_LIK, c)) for c in mf_likert(U_LIK)]
    mu_p = [float(np.interp(np.clip(p, 0, 100), U_PCT, c)) for c in mf_persen(U_PCT)]
    return mu_u, mu_d, mu_p

def alfa_aturan(u, d, p):
    mu_u, mu_d, mu_p = fuzzifikasi(u, d, p)
    return [(min(mu_u[i], mu_d[j], mu_p[k]), RULES[(i, j, k)])
            for (i, j, k) in RULES]

def centroid_trapesium(agg):
    """Centroid = integral(z*mu dz) / integral(mu dz), integral aturan trapesium."""
    dz_ = np.diff(U_OUT)
    luas = np.sum((agg[:-1] + agg[1:]) / 2 * dz_)
    momen = np.sum((U_OUT[:-1] * agg[:-1] + U_OUT[1:] * agg[1:]) / 2 * dz_)
    return float(momen / luas)

def infer_mamdani(u, d, p, return_curve=False):
    agg = np.zeros_like(U_OUT)
    for a, kons in alfa_aturan(u, d, p):
        if a > 0:
            agg = np.maximum(agg, np.minimum(a, MF_OUT[kons]))      # MIN-MAX
    skor = centroid_trapesium(agg) if agg.max() > 0 else 50.0       # Centroid
    return (skor, agg) if return_curve else skor

def infer_sugeno(u, d, p):
    num = den = 0.0
    for a, kons in alfa_aturan(u, d, p):
        if a > 0:
            num += a * SUGENO_Z[kons]; den += a
    return num / den if den > 0 else 50.0

def z_tsukamoto(alfa, kons):
    # Kurva monotonik: Rendah turun (45->25), Sedang naik (30->50), Tinggi naik (55->75)
    if kons == 0: return 45.0 - alfa * 20.0
    if kons == 1: return 30.0 + alfa * 20.0
    return 55.0 + alfa * 20.0

def infer_tsukamoto(u, d, p):
    num = den = 0.0
    for a, kons in alfa_aturan(u, d, p):
        if a > 0:
            num += a * z_tsukamoto(a, kons); den += a
    return num / den if den > 0 else 50.0

METODE = {"Mamdani": infer_mamdani, "Sugeno": infer_sugeno, "Tsukamoto": infer_tsukamoto}

# %% BLOK 8 - Pendekatan A: skor per MASALAH (rata-rata urgensi, dampak, % terdampak)
hasil = ringkas.copy()
for nm, f in METODE.items():
    hasil[f"Skor_{nm}"] = [f(r.urgensi, r.dampak, r.pct_terdampak) for r in ringkas.itertuples()]
for nm in METODE:
    # skor seri (mis. Sugeno semua 85,00) diberi peringkat rata-rata (2,5), bukan 1
    hasil[f"Rank_{nm}"] = hasil[f"Skor_{nm}"].round(6).rank(ascending=False, method="average")
# Sesuai Subbab 2.8 & Tabel 9: jumlah pilihan yang sama diberi peringkat rata-rata
hasil["Rank_Suara"] = hasil["suara_prioritas"].rank(ascending=False, method="average")
hasil["Rank_Pakar"] = hasil.index.map(URUTAN_PAKAR)

print("\n=== PENDEKATAN A: SKOR & PERINGKAT PER MASALAH ===")
print(hasil[[c for c in hasil.columns if c.startswith(("Skor_", "Rank_"))] + ["suara_prioritas"]]
      .round(2).to_string())

# %% BLOK 9 - Pendekatan B: skor per RESPONDEN lalu dirata-rata per masalah (uji ketahanan)
for nm, f in METODE.items():
    valid[f"Skor_{nm}"] = [f(r.urgensi, r.dampak, r.pct_terdampak) for r in valid.itertuples()]
hasil_B = valid.groupby("masalah")[[f"Skor_{n}" for n in METODE]].mean().reindex(ringkas.index)
for nm in METODE:
    hasil_B[f"Rank_{nm}"] = hasil_B[f"Skor_{nm}"].round(6).rank(ascending=False, method="average")
print("\n=== PENDEKATAN B: RATA-RATA SKOR RESPONDEN PER MASALAH ===")
print(hasil_B.round(2).to_string())

# %% BLOK 10 - Evaluasi: kesesuaian peringkat fuzzy vs pilihan responden & urutan pakar
ev = []
for nm in METODE:
    # scipy.stats.spearmanr & kendalltau otomatis menerapkan koreksi angka kembar (tie correction)
    rho, _ = spearmanr(hasil[f"Skor_{nm}"], hasil["suara_prioritas"])
    tau, _ = kendalltau(hasil[f"Skor_{nm}"], hasil["suara_prioritas"])
    rho_pakar, _ = spearmanr(hasil[f"Rank_{nm}"], hasil["Rank_Pakar"])
    tau_pakar, _ = kendalltau(hasil[f"Rank_{nm}"], hasil["Rank_Pakar"])
    rentang = hasil[f"Skor_{nm}"].max() - hasil[f"Skor_{nm}"].min()
    top1 = "Seri (skor sama)" if rentang < 1e-6 else hasil[f"Skor_{nm}"].idxmax()
    ev.append({"Metode": nm, "Spearman": rho, "Kendall": tau,
               "Spearman_vs_Pakar": rho_pakar, "Kendall_vs_Pakar": tau_pakar,
               "Prioritas_1": top1,
               "Sesuai_Suara_Tertinggi": top1 == hasil["suara_prioritas"].idxmax(),
               "Rentang_Skor": rentang})
eval_df = pd.DataFrame(ev).set_index("Metode")
print("\n=== EVALUASI KESESUAIAN DENGAN PILIHAN RESPONDEN & URUTAN PAKAR ===")
print(eval_df.round(3).to_string())
print("Catatan: hanya 4 alternatif, jadi korelasi peringkat bersifat indikatif.")

# Korelasi antar metode
skor_cols = [f"Skor_{n}" for n in METODE]
print("\nKorelasi Spearman antar metode:")
print(hasil[skor_cols].corr(method="spearman").round(3).to_string())
print("Selisih skor maks-min antar-metode (per masalah):")
print((hasil[skor_cols].max(axis=1) - hasil[skor_cols].min(axis=1)).round(2).to_string())

# %% BLOK 11 - Visualisasi hasil
fig, ax = plt.subplots(1, 2, figsize=(15, 4.8))
hasil[skor_cols].rename(columns=lambda c: c[5:]).plot(
    kind="bar", ax=ax[0], color=["#0f2942", "#0284c7", "#d97706"], rot=15)
for cont in ax[0].containers: ax[0].bar_label(cont, fmt="%.1f", fontsize=8, padding=2)
ax[0].set(title="Skor Prioritas per Masalah (3 Metode)", ylabel="Skor (0-100)", xlabel="")
ax[0].set_ylim(0, 100); ax[0].grid(axis="y", alpha=.3)

ax[1].bar(hasil.index, hasil["suara_prioritas"], color="#16a34a")
for i, v in enumerate(hasil["suara_prioritas"]): ax[1].text(i, v + .2, str(v), ha="center")
ax[1].set(title="Pilihan Prioritas Responden (Pembanding)", ylabel="Jumlah responden")
ax[1].tick_params(axis="x", rotation=15); ax[1].grid(axis="y", alpha=.3)
plt.tight_layout(); plt.savefig("grafik_2_skor_vs_suara.png", dpi=150); plt.show()

# Contoh agregasi Mamdani untuk masalah dengan skor tertinggi
top = hasil["Skor_Mamdani"].idxmax(); r = ringkas.loc[top]
s_m, kurva = infer_mamdani(r.urgensi, r.dampak, r.pct_terdampak, return_curve=True)
plt.figure(figsize=(9, 4))
plt.plot(U_OUT, kurva, color="#0f2942", label="Agregasi Mamdani")
plt.fill_between(U_OUT, 0, kurva, color="#bae6fd", alpha=.6)
plt.axvline(s_m, color="#dc2626", ls="--", label=f"Mamdani {s_m:.2f}")
plt.axvline(infer_sugeno(r.urgensi, r.dampak, r.pct_terdampak), color="#16a34a", ls="-.",
            label=f"Sugeno {infer_sugeno(r.urgensi, r.dampak, r.pct_terdampak):.2f}")
plt.axvline(infer_tsukamoto(r.urgensi, r.dampak, r.pct_terdampak), color="#d97706", ls=":",
            label=f"Tsukamoto {infer_tsukamoto(r.urgensi, r.dampak, r.pct_terdampak):.2f}")
plt.title(f"Titik Defuzzifikasi - {top}"); plt.xlabel("Skor"); plt.ylabel("μ")
plt.legend(loc="upper left"); plt.grid(alpha=.3); plt.tight_layout()
plt.savefig("grafik_3_defuzzifikasi.png", dpi=150); plt.show()

# Permukaan kendali Mamdani pada % terdampak = 98% (Gambar 5 pada artikel)
grid_u = np.linspace(1, 5, 25)
grid_d = np.linspace(1, 5, 25)
UU, DD = np.meshgrid(grid_u, grid_d)
ZZ = np.vectorize(lambda u_, d_: infer_mamdani(u_, d_, 98.0))(UU, DD)
fig_surf = plt.figure(figsize=(8, 6))
ax_surf = fig_surf.add_subplot(111, projection="3d")
ax_surf.plot_surface(UU, DD, ZZ, cmap="viridis", edgecolor="none", alpha=0.95)
ax_surf.set(xlabel="Urgensi", ylabel="Dampak", zlabel="Skor",
            title="Permukaan Kendali Mamdani (% Terdampak = 98%)")
plt.tight_layout(); plt.savefig("grafik_4_permukaan_mamdani.png", dpi=150); plt.show()

# %% BLOK 12 - Sensitivitas bobot aturan (apakah peringkat berubah?)
sens = []
for w in [(0.375, 0.225, 0.40), (0.40, 0.40, 0.20), (0.34, 0.33, 0.33), (0.50, 0.30, 0.20)]:
    RULES.clear()
    for idx in itertools.product(range(3), repeat=3):
        ind = sum(l * x for l, x in zip(idx, w))
        RULES[idx] = 0 if ind < AMBANG_RENDAH else (1 if ind <= AMBANG_TINGGI else 2)
    for nm, f in METODE.items():
        sk = pd.Series({m: f(r.urgensi, r.dampak, r.pct_terdampak) for m, r in ringkas.iterrows()})
        sens.append({"Bobot(U,D,P)": str(w), "Metode": nm,
                     "Urutan": " > ".join(sk.sort_values(ascending=False).index)})
sens_df = pd.DataFrame(sens)
print("\n=== SENSITIVITAS BOBOT ===")
print(sens_df.to_string(index=False))
# kembalikan aturan ke bobot utama
RULES.clear()
for idx in itertools.product(range(3), repeat=3):
    ind = sum(l * x for l, x in zip(idx, BOBOT))
    RULES[idx] = 0 if ind < AMBANG_RENDAH else (1 if ind <= AMBANG_TINGGI else 2)

# %% BLOK 13 - OUTPUT UTAMA: tingkat prioritas tiap masalah
T_RENDAH, T_TINGGI = 37.5, 62.5          # titik potong MF output (derajat 0,5)

def kategori(s):
    return "Rendah" if s < T_RENDAH else ("Sedang" if s <= T_TINGGI else "Tinggi")

def label_urut(r):
    return {1: "Prioritas 1 (Utama)", 2: "Prioritas 2", 3: "Prioritas 3", 4: "Prioritas 4"}[r]

out = pd.DataFrame(index=ringkas.index)
for nm in METODE:
    out[f"Skor_{nm}"] = hasil[f"Skor_{nm}"].round(2)
    out[f"Kategori_{nm}"] = hasil[f"Skor_{nm}"].map(kategori)
    out[f"Rank_{nm}"] = hasil[f"Rank_{nm}"]
out["Rata2_Rank"] = out[[f"Rank_{n}" for n in METODE]].mean(axis=1)
out["Tingkat_Prioritas"] = out["Rata2_Rank"].rank(method="min").astype(int).map(label_urut)
out = out.sort_values("Rata2_Rank")
print("\n=== TINGKAT PRIORITAS KASUS (konsensus 3 metode) ===")
print(out.to_string())
print("\nCatatan: kategori absolut (Rendah/Sedang/Tinggi) bergantung skala tiap metode;"
      "\nuntuk menentukan urutan penanganan gunakan Rank / Tingkat_Prioritas.")

# %% BLOK 14 - Kecepatan komputasi (median dari 30 kali ulang)
import time
def waktu_ms(func, data, ulang=30):
    hasil_t = []
    for _ in range(ulang):
        t0 = time.perf_counter()
        for u, d, p in data: func(u, d, p)
        hasil_t.append((time.perf_counter() - t0) * 1000)
    return float(np.median(hasil_t))

data_A = [(r.urgensi, r.dampak, r.pct_terdampak) for r in ringkas.itertuples()]
data_B = list(valid[["urgensi", "dampak", "pct_terdampak"]].itertuples(index=False, name=None))
waktu = pd.DataFrame({
    "Waktu_A_4_masalah_ms": {n: waktu_ms(f, data_A) for n, f in METODE.items()},
    "Waktu_B_responden_ms": {n: waktu_ms(f, data_B) for n, f in METODE.items()},
})
waktu["Per_kasus_ms"] = waktu["Waktu_B_responden_ms"] / len(data_B)
waktu["x_Sugeno"] = waktu["Waktu_B_responden_ms"] / waktu.loc["Sugeno", "Waktu_B_responden_ms"]
print("\n=== KECEPATAN KOMPUTASI (MEDIAN 30 ULANGAN) ===")
print(waktu.round(3).to_string())

# %% BLOK 15 - Ringkasan perbandingan 3 metode (Tabel 5 pada artikel)
konsist = {}
for nm in METODE:   # kekonsistenan peringkat Pendekatan A vs B
    konsist[nm] = spearmanr(hasil[f"Skor_{nm}"], hasil_B[f"Skor_{nm}"])[0]
banding = pd.DataFrame({
    "Kesesuaian_vs_Suara(Spearman)": eval_df["Spearman"],
    "Kesesuaian_vs_Suara(Kendall)": eval_df["Kendall"],
    "Kesesuaian_vs_Pakar(Spearman)": eval_df["Spearman_vs_Pakar"],
    "Kesesuaian_vs_Pakar(Kendall)": eval_df["Kendall_vs_Pakar"],
    "Daya_Pisah(rentang skor)": eval_df["Rentang_Skor"],
    "Konsistensi_A_vs_B(Spearman)": pd.Series(konsist),
    "Waktu_ms": waktu["Waktu_B_responden_ms"],
    "Waktu_per_kasus_ms": waktu["Per_kasus_ms"],
    "Prioritas_1": eval_df["Prioritas_1"],
})
skor_peringkat = pd.DataFrame({
    "Kesesuaian": banding["Kesesuaian_vs_Suara(Spearman)"].rank(ascending=False),
    "Konsistensi": banding["Konsistensi_A_vs_B(Spearman)"].rank(ascending=False),
    "Daya_Pisah": banding["Daya_Pisah(rentang skor)"].rank(ascending=False),
    "Kecepatan": banding["Waktu_ms"].rank(ascending=True),
})
banding["Rata2_Peringkat_Kriteria"] = skor_peringkat.mean(axis=1)
print("\n=== PERBANDINGAN 3 METODE (TABEL 5) ===")
print(banding.round(3).sort_values("Rata2_Peringkat_Kriteria").to_string())
terbaik = banding["Rata2_Peringkat_Kriteria"].idxmin()
tercepat = waktu["Waktu_B_responden_ms"].idxmin()
print(f"\nPaling seimbang (indikatif): {terbaik} | Tercepat: {tercepat}")
print("Catatan: dengan 4 alternatif, tafsirkan sebagai indikatif, bukan bukti statistik.")

# %% BLOK 16 - Stabilitas peringkat (Rumusan Masalah 3): bobot aturan & bootstrap responden
from scipy.stats import friedmanchisquare, wilcoxon

def set_rules(w):
    RULES.clear()
    for idx in itertools.product(range(3), repeat=3):
        ind = sum(l * x for l, x in zip(idx, w))
        RULES[idx] = 0 if ind < AMBANG_RENDAH else (1 if ind <= AMBANG_TINGGI else 2)

# (a) Stabilitas terhadap bobot aturan: peringkat tiap masalah pada 4 skenario bobot
SKENARIO = [(0.375, 0.225, 0.40), (0.40, 0.40, 0.20), (0.34, 0.33, 0.33), (0.50, 0.30, 0.20)]
stab_rows = []
for nm, f in METODE.items():
    rk = []
    for w in SKENARIO:
        set_rules(w)
        sk = pd.Series({m: f(r.urgensi, r.dampak, r.pct_terdampak) for m, r in ringkas.iterrows()})
        rk.append(sk.round(6).rank(ascending=False, method="min"))
    rk = pd.DataFrame(rk)                                # skenario x masalah
    taus = [kendalltau(rk.iloc[i], rk.iloc[j])[0]
            for i in range(len(rk)) for j in range(i + 1, len(rk))]
    stab_rows.append({"Metode": nm,
                      "Jadwal_peringkat1_(dari_4_skenario)": int((rk["Jadwal Kuliah"] == 1).sum()),
                      "Rata2_Kendall_antar_skenario": float(np.nanmean(taus)),
                      "Rentang_peringkat_maks": float((rk.max() - rk.min()).max())})
set_rules(BOBOT)
stab_bobot = pd.DataFrame(stab_rows).set_index("Metode")
print("\n=== STABILITAS TERHADAP BOBOT ATURAN ===")
print(stab_bobot.round(3).to_string())

# (b) Stabilitas terhadap sampel: bootstrap 500x atas responden
rng = np.random.default_rng(42)
nama_m = [m[0] for m in MASALAH]
piv = lambda col: long_df.pivot(index="responden", columns="masalah", values=col)[nama_m]
YA = (piv("mengalami") == "YA").values
UR, DP = piv("urgensi").values, piv("dampak").values
B = 500
cnt = {nm: pd.Series(0, index=nama_m, dtype=float) for nm in METODE}
for _ in range(B):
    ii = rng.integers(0, N_RESP, N_RESP)
    inp = []
    for k in range(4):
        mk = YA[ii, k] & ~np.isnan(UR[ii, k]) & ~np.isnan(DP[ii, k])
        inp.append((np.nanmean(UR[ii, k][mk]), np.nanmean(DP[ii, k][mk]), YA[ii, k].mean() * 100))
    for nm, f in METODE.items():
        sk = np.round([f(*x) for x in inp], 6)
        ganda = np.where(sk == sk.max())[0]            # jika seri, bagi rata
        for g in ganda:
            cnt[nm].iloc[int(g)] += 1.0 / len(ganda)
boot = pd.DataFrame(cnt) / B * 100
boot.columns = [f"%Peringkat1_{c}" for c in boot.columns]
print("\n=== BOOTSTRAP 500x: % kemunculan sebagai Prioritas 1 ===")
print(boot.round(1).to_string())

# (c) Uji Friedman + Wilcoxon (Bonferroni) pada skor per responden (Pendekatan B)
sm, ss, st = (valid[f"Skor_{n}"] for n in METODE)
fr = friedmanchisquare(sm, ss, st)
print(f"\n=== UJI FRIEDMAN === chi2={fr.statistic:.3f}, p={fr.pvalue:.4g}")
pasangan = [("Mamdani", "Sugeno"), ("Mamdani", "Tsukamoto"), ("Sugeno", "Tsukamoto")]
wil = pd.DataFrame([{"Pasangan": f"{a} vs {b}",
                     "p_Wilcoxon": wilcoxon(valid[f"Skor_{a}"], valid[f"Skor_{b}"]).pvalue,
                     "p_Bonferroni": min(1.0, wilcoxon(valid[f"Skor_{a}"], valid[f"Skor_{b}"]).pvalue * 3)}
                    for a, b in pasangan]).set_index("Pasangan")
print(wil.to_string())

# %% BLOK 17 - Pembenaran teknik defuzzifikasi Mamdani (centroid vs bisector, MOM, SOM, LOM)
set_rules(BOBOT)
def agregasi_mamdani(u, d, p):
    agg = np.zeros_like(U_OUT)
    for a, kons in alfa_aturan(u, d, p):
        if a > 0:
            agg = np.maximum(agg, np.minimum(a, MF_OUT[kons]))
    return agg

def defuzz_varian(agg):
    cs = np.cumsum(agg)
    puncak = U_OUT[np.isclose(agg, agg.max())]
    return {"Centroid": centroid_trapesium(agg),
            "Bisector": float(U_OUT[np.searchsorted(cs, cs[-1] / 2)]),
            "MOM": float(puncak.mean()), "SOM": float(puncak.min()), "LOM": float(puncak.max())}

dz = pd.DataFrame({m: defuzz_varian(agregasi_mamdani(r.urgensi, r.dampak, r.pct_terdampak))
                   for m, r in ringkas.iterrows()}).T
print("\n=== VARIAN DEFUZZIFIKASI MAMDANI ===")
print(dz.round(2).to_string())
print("Peringkat:"); print(dz.rank(ascending=False, method="min").astype(int).to_string())
print("Rentang skor (daya pisah):"); print((dz.max() - dz.min()).round(2).to_string())

# %% BLOK 18 - Validasi pakar: bobot, kewajaran aturan, dan urutan prioritas (Tabel 7, 8, 9)
# (a) Tabel 7: Perbandingan bobot faktor menurut pakar dan model
set_rules(BOBOT)
rules_model_27 = dict(RULES)
set_rules(BOBOT_PAKAR)
rules_pakar_27 = dict(RULES)
perubahan_27_aturan = sum(rules_model_27[k] != rules_pakar_27[k] for k in rules_model_27)
set_rules(BOBOT)

validasi_bobot_df = pd.DataFrame({
    "Faktor": ["Urgensi", "Dampak", "% Terdampak", "Total"],
    "Poin_Pakar": [POIN_PAKAR["Urgensi"], POIN_PAKAR["Dampak"], POIN_PAKAR["% Terdampak"], sum(POIN_PAKAR.values())],
    "Bobot_Pakar": BOBOT_PAKAR + [sum(BOBOT_PAKAR)],
    "Bobot_Model": BOBOT + [sum(BOBOT)],
})
validasi_bobot_df["Selisih_Abs"] = (validasi_bobot_df["Bobot_Pakar"] - validasi_bobot_df["Bobot_Model"]).abs()
print("\n=== VALIDASI PAKAR A: BOBOT FAKTOR (TABEL 7) ===")
print(validasi_bobot_df.round(3).to_string(index=False))
print(f"Perubahan konsekuen dari 27 aturan jika memakai bobot pakar: {perubahan_27_aturan} aturan")

# (b) Tabel 8: Kewajaran 6 kombinasi aturan menurut pakar & uji pengaruh perbedaan aturan
kat_idx = {k: i for i, k in enumerate(KATS)}
uji_rows = []
for no, (u_k, d_k, p_k, pakar_k) in enumerate(UJI_ATURAN_PAKAR, start=1):
    idx_3 = (kat_idx[u_k], kat_idx[d_k], kat_idx[p_k])
    model_k = KATS[rules_model_27[idx_3]]
    uji_rows.append({
        "No": no,
        "Kombinasi(U,D,P)": f"{u_k[0]}, {d_k[0]}, {p_k[0]}",
        "Model": model_k,
        "Pakar": pakar_k,
        "Sesuai": "Ya" if model_k == pakar_k else "Tidak",
    })
validasi_aturan_df = pd.DataFrame(uji_rows)
persen_sesuai_aturan = (validasi_aturan_df["Sesuai"] == "Ya").mean() * 100

# Periksa pengaruh penggantian setiap aturan yang berbeda dengan pilihan pakar
selisih_skor_uji = {}
for u_k, d_k, p_k, pakar_k in UJI_ATURAN_PAKAR:
    idx_3 = (kat_idx[u_k], kat_idx[d_k], kat_idx[p_k])
    if KATS[rules_model_27[idx_3]] != pakar_k:
        set_rules(BOBOT)
        RULES[idx_3] = kat_idx[pakar_k]
        for nm, f in METODE.items():
            skor_uji = pd.Series({m: f(r.urgensi, r.dampak, r.pct_terdampak) for m, r in ringkas.iterrows()})
            selisih_skor_uji[nm] = float((skor_uji - hasil[f"Skor_{nm}"]).abs().max())
set_rules(BOBOT)

print("\n=== VALIDASI PAKAR B: KEWAJARAN 6 ATURAN (TABEL 8) ===")
print(validasi_aturan_df.to_string(index=False))
print(f"Kesesuaian aturan dengan pakar: {(validasi_aturan_df['Sesuai'] == 'Ya').sum()}/{len(validasi_aturan_df)} ({persen_sesuai_aturan:.1f}%)")
if selisih_skor_uji:
    print("Selisih skor maks saat aturan berbeda diganti pilihan pakar:", selisih_skor_uji)

# (c) Tabel 9: Perbandingan peringkat pakar, mahasiswa, Model A, dan Model B
urutan_baris_t9 = ["Gangguan SIA", "Jadwal Kuliah", "Info Lokasi Ruang", "Transparansi Nilai"]
rank_model_A = out["Rata2_Rank"].reindex(ringkas.index).rank(ascending=True, method="average")
rank_model_B = hasil_B[[f"Rank_{n}" for n in METODE]].mean(axis=1).rank(ascending=True, method="average")

peringkat_pakar_df = pd.DataFrame({
    "Pakar": pd.Series(URUTAN_PAKAR),
    "Mahasiswa": hasil["Rank_Suara"],
    "Model_A": rank_model_A,
    "Model_B": rank_model_B,
}).reindex(urutan_baris_t9)

kor_pakar = pd.DataFrame(index=["Spearman vs pakar", "Kendall vs pakar"], columns=peringkat_pakar_df.columns, dtype=object)
kor_pakar["Pakar"] = "—"
for kol in ["Mahasiswa", "Model_A", "Model_B"]:
    kor_pakar.loc["Spearman vs pakar", kol] = round(float(spearmanr(peringkat_pakar_df["Pakar"], peringkat_pakar_df[kol])[0]), 3)
    kor_pakar.loc["Kendall vs pakar", kol] = round(float(kendalltau(peringkat_pakar_df["Pakar"], peringkat_pakar_df[kol])[0]), 3)

tabel_9_df = pd.concat([peringkat_pakar_df.round(2), kor_pakar])
print("\n=== VALIDASI PAKAR C: PERINGKAT PAKAR, MAHASISWA, & MODEL (TABEL 9) ===")
print(tabel_9_df.to_string())

# %% BLOK 19 - Ekspor hasil ke Excel
with pd.ExcelWriter("Hasil_Komparasi_Fuzzy.xlsx") as w:
    dz.round(3).to_excel(w, sheet_name="Varian_Defuzzifikasi")
    stab_bobot.round(3).to_excel(w, sheet_name="Stabilitas_Bobot")
    boot.round(1).to_excel(w, sheet_name="Bootstrap")
    wil.to_excel(w, sheet_name="Uji_Wilcoxon")
    out.to_excel(w, sheet_name="Tingkat_Prioritas")
    waktu.round(3).to_excel(w, sheet_name="Kecepatan")
    banding.round(3).to_excel(w, sheet_name="Perbandingan_Metode")
    ringkas.round(3).to_excel(w, sheet_name="Data_Masukan")
    hasil.round(3).to_excel(w, sheet_name="A_Skor_per_Masalah")
    hasil_B.round(3).to_excel(w, sheet_name="B_Skor_per_Responden")
    eval_df.round(3).to_excel(w, sheet_name="Evaluasi")
    rule_df.to_excel(w, sheet_name="Rule_Base_27", index=False)
    sens_df.to_excel(w, sheet_name="Sensitivitas", index=False)
    validasi_bobot_df.round(3).to_excel(w, sheet_name="Validasi_Bobot_Pakar", index=False)
    validasi_aturan_df.to_excel(w, sheet_name="Validasi_Aturan_Pakar", index=False)
    tabel_9_df.to_excel(w, sheet_name="Peringkat_vs_Pakar")
print("\nSelesai. File: Hasil_Komparasi_Fuzzy.xlsx + grafik_*.png")
