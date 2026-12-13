# NusaGap — Pemetaan Multivariat Ketimpangan Pembangunan Manusia Indonesia 2026

**NusaGap** merupakan proyek analisis data multivariat dan aplikasi web interaktif untuk memetakan pola ketimpangan (*gap*) serta segmentasi capaian pembangunan manusia pada seluruh **514 kabupaten/kota di Indonesia tahun 2026**.

## Latar Belakang & Tujuan
Evaluasi pembangunan daerah yang hanya bertumpu pada satu angka agregat sering kali menyamarkan disparitas pada dimensi pendidikan dan daya beli masyarakat. **NusaGap** menerapkan pendekatan *unsupervised learning* secara multivariat pada dataset resmi Badan Pusat Statistik (BPS) 2026 yang mencakup empat indikator utama:
1. **Indeks Pembangunan Manusia (IPM)**
2. **Pengeluaran per Kapita Disesuaikan** (Ribu Rupiah/orang/tahun)
3. **Harapan Lama Sekolah (HLS)** (Tahun)
4. **Rata-rata Lama Sekolah (RLS)** (Tahun)

## Metodologi & Fitur Utama
- **Prapemrosesan Data:** Deteksi *outlier* menggunakan metode $1.5 \times \text{IQR}$, penanganan nilai ekstrem dengan *Winsorizing* (persentil 5%–95%), dan standardisasi *Z-Score*.
- **Komparasi 4 Algoritma Clustering:** K-Means, *Hierarchical Agglomerative Clustering* (Ward), *Gaussian Mixture Model* (GMM), dan DBSCAN.
- **Evaluasi & Validasi Statistik:** Pengukuran *Silhouette Score*, *Davies-Bouldin Index*, *Calinski-Harabasz Index*, serta uji signifikansi *One-Way* ANOVA dan *post-hoc* Tukey HSD.
- **Dashboard Interaktif:** Eksplorasi sebaran klaster, pencarian profil kabupaten/kota, dan perbandingan capaian indikator antarwilayah.

## Tim Penyusun (Kelompok 5)
Program Studi S-1 Kecerdasan Artifisial, FMIPA — Universitas Negeri Surabaya:
- **Shelma Nasywa Ramadhani Munir** (25032014056)
- **Khaira Humaira** (25032014047)
- **Khashia Arifa Zahra** (25032014019)
