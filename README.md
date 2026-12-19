# Hybrid SARIMAX-ANN — Peramalan Penumpang Domestik Bandara Juanda

> Dokumentasi proyek Tugas Besar Analisis Deret Waktu. README ini menjelaskan dataset, tahapan pemodelan, potongan kode utama, hasil evaluasi, diagnostik residual, dan proyeksi 36 bulan.

## Deskripsi Proyek

Proyek ini mengembangkan model **Hybrid SARIMAX-ANN** untuk meramalkan jumlah penumpang pesawat domestik di Bandara Internasional Juanda Surabaya. SARIMAX digunakan untuk menangkap pola linear, tren, musiman, dan pengaruh variabel eksogen. Artificial Neural Network (ANN) digunakan untuk mempelajari pola residual SARIMAX yang belum tertangkap oleh model dasar.

Model hybrid dibentuk dengan menjumlahkan prediksi SARIMAX dan prediksi residual ANN pada skala logaritmik, kemudian hasilnya dikembalikan ke skala jumlah penumpang menggunakan fungsi eksponensial.

## 1. Dataset dan Variabel

Dataset berisi jumlah penumpang domestik Bandara Juanda dengan frekuensi bulanan, periode **Januari 2017–Oktober 2026**, sebanyak **118 observasi**.

| Komponen | Keterangan |
|---|---|
| Variabel target (Y) | `total` — jumlah penumpang domestik |
| `lebaran` | Indikator bulan Lebaran |
| `sebelum_lebaran` | Indikator satu bulan sebelum Lebaran |
| `covid` | Indikator periode COVID-19, April 2020–Desember 2021 |
| `covid_berat` | Indikator bulan COVID berat: April–Juni 2020 serta Juli–Agustus 2021 |
| Transformasi target | Logaritma natural, `np.log(total)` |
| Frekuensi | Bulanan (`MS`) |

Pemeriksaan awal pada notebook menunjukkan 118 observasi, tidak terdapat missing value pada target maupun variabel eksogen.

### Potongan kode pembacaan data

```python
df = pd.read_csv("/content/penumpang_domestik_juanda_2017_2026.csv")
df["bulan"] = pd.to_datetime(df["bulan"])
df = df.set_index("bulan").asfreq("MS")

y = np.log(df["total"].astype(float))
X = buat_eksogen(df.index)
```

**Catatan variabel eksogen:** notebook menggunakan empat kolom eksogen, termasuk `covid_berat`. Indikator Lebaran dan sebelum Lebaran dinolkan selama periode COVID sesuai implementasi kode. Tanggal Lebaran 2027–2029 yang digunakan untuk proyeksi merupakan asumsi kalender pada notebook dan perlu diperbarui apabila tanggal resmi berbeda.

## 2. Konfigurasi Model dan Pembagian Data

| Parameter | Nilai | Keterangan |
|---|---:|---|
| `ORDER` | `(1, 1, 1)` | Komponen nonmusiman ARIMA |
| `SEASONAL_ORDER` | `(0, 1, 1, 12)` | Komponen musiman dengan periode 12 bulan |
| `WINDOW` | `6` | Enam residual sebelumnya sebagai input ANN |
| `BURN` | `13` | Penghilangan residual awal akibat differencing |
| Horizon pendek | 12 bulan | 12 observasi terakhir sebagai testing |
| Horizon panjang | 36 bulan | 36 observasi terakhir sebagai testing |

Pembagian data dilakukan secara kronologis. Data sebelum periode testing digunakan untuk pelatihan, sedangkan periode terakhir digunakan untuk evaluasi out-of-sample.

```python
ORDER = (1, 1, 1)
SEASONAL_ORDER = (0, 1, 1, 12)
WINDOW = 6
BURN = ORDER[1] + SEASONAL_ORDER[1] * SEASONAL_ORDER[3]
```

## 3. Pemodelan SARIMAX

SARIMAX dilatih menggunakan target yang telah ditransformasi log dan empat variabel eksogen. Estimasi dilakukan dengan maksimum 500 iterasi. Kode tidak menetapkan `enforce_stationarity` maupun `enforce_invertibility`, sehingga keduanya mengikuti nilai default library.

```python
def fit_sarimax(y_train, X_train):
    model = SARIMAX(
        y_train,
        exog=X_train,
        order=ORDER,
        seasonal_order=SEASONAL_ORDER
    )
    result = model.fit(disp=False, maxiter=500)
    return result
```

## 4. Ekstraksi dan Persiapan Residual

Residual SARIMAX digunakan sebagai target pembelajaran ANN. Residual awal sebanyak `BURN` observasi dihilangkan. Selanjutnya, data disusun menggunakan sliding window enam residual sebelumnya untuk memprediksi residual berikutnya.

Satu sampel terdiri atas enam residual input dan satu residual target. Sampel dikecualikan apabila salah satu dari tujuh observasi tersebut berada pada periode COVID. Dengan demikian, ANN dilatih menggunakan sampel residual non-COVID. Namun, deret residual pasca-burn-in yang digunakan pada tahap forecast tetap mencakup residual COVID.

```python
for i in range(WINDOW, len(residual)):
    tanggal_window = residual.index[i-WINDOW:i+1]
    if covid_mask.loc[tanggal_window].any():
        continue
    X_res.append(residual.iloc[i-WINDOW:i].values)
    y_res.append(residual.iloc[i])
```

Jumlah sampel yang tercatat pada eksekusi evaluasi:

| Skenario | Residual setelah burn-in | Sampel ANN non-COVID | ANN dilatih |
|---|---:|---:|---:|
| Testing 12 bulan | 93 | 60 | 20 |
| Testing 36 bulan | 69 | 36 | 20 |
| Pelatihan ulang seluruh data untuk forecast | 105 | 72 | 20 |

## 5. Pemodelan Artificial Neural Network (ANN)

ANN menggunakan `MLPRegressor` dengan satu hidden layer berisi empat neuron. Input dan target residual distandardisasi menggunakan `StandardScaler`. Ensemble dibentuk dengan melatih 20 ANN menggunakan random state 0–19, kemudian hasil prediksi residual dirata-ratakan.

| Konfigurasi ANN | Nilai |
|---|---|
| Algoritma | Multilayer Perceptron Regressor (`MLPRegressor`) |
| Hidden layer | `(4,)` |
| Activation | `tanh` |
| Solver | `lbfgs` |
| Regularisasi (`alpha`) | `1.0` |
| Maksimum iterasi | `2000` |
| Jumlah model ensemble | `20` |
| Random state | `0` sampai `19` |

```python
ann = MLPRegressor(
    hidden_layer_sizes=(4,),
    activation="tanh",
    solver="lbfgs",
    alpha=1.0,
    max_iter=2000,
    random_state=seed
)
ann.fit(X_scaled, y_scaled)
```

## 6. Pembentukan Hybrid SARIMAX-ANN

Prediksi residual ANN ditambahkan ke prediksi SARIMAX pada skala logaritmik. Persamaan yang digunakan:

\[
\widehat{\log(Y_t)}_{Hybrid}
= \widehat{\log(Y_t)}_{SARIMAX} + \widehat{e_t}_{ANN}
\]

Kemudian dikembalikan ke skala asli:

\[
\widehat{Y_t}_{Hybrid}
= \exp\left(\widehat{\log(Y_t)}_{Hybrid}\right)
\]

Prediksi residual dibuat secara rekursif. Hasil prediksi residual sebelumnya dimasukkan kembali ke window untuk menghasilkan prediksi periode berikutnya. Pada implementasi notebook, prediksi residual dibatasi menggunakan kuantil 1% dan 99% dari `last_residual` yang diberikan ke fungsi forecast. Deret tersebut merupakan residual pasca-burn-in dan masih mencakup periode COVID, meskipun sampel pelatihan ANN telah mengecualikan window COVID.

## 7. Evaluasi Model

Evaluasi dilakukan dengan tiga metrik:

- **MAPE (Mean Absolute Percentage Error):** rata-rata persentase kesalahan prediksi.
- **RMSE (Root Mean Squared Error):** akar rata-rata kuadrat kesalahan, lebih sensitif terhadap kesalahan besar.
- **MAE (Mean Absolute Error):** rata-rata nilai absolut kesalahan prediksi.

Semakin kecil nilai metrik, semakin kecil kesalahan peramalan pada periode pengujian.

### Hasil evaluasi terbaru dari notebook

| Horizon | Model | MAPE (%) | RMSE | MAE |
|---|---|---:|---:|---:|
| 12 bulan | SARIMAX | **7.00** | **78,850.08** | **61,405.02** |
| 12 bulan | Hybrid SARIMAX-ANN | 8.11 | 95,188.59 | 72,160.67 |
| 36 bulan | SARIMAX | **8.97** | 103,210.92 | **78,979.08** |
| 36 bulan | Hybrid SARIMAX-ANN | 9.09 | **102,672.80** | 80,493.61 |

<img width="1389" height="990" alt="image" src="https://github.com/user-attachments/assets/b389b7db-e016-4cbe-ab66-147ea0c35c08" />


### Analisis hasil evaluasi

**Pengujian 12 bulan.** SARIMAX menghasilkan nilai kesalahan lebih rendah pada ketiga metrik. MAPE SARIMAX sebesar 7.00%, lebih rendah daripada Hybrid sebesar 8.11%. RMSE dan MAE SARIMAX juga lebih rendah. Pada horizon ini, penambahan ANN belum meningkatkan akurasi peramalan.

**Pengujian 36 bulan.** Hasil kedua model relatif berimbang. SARIMAX memiliki MAPE dan MAE yang lebih rendah, sedangkan Hybrid memiliki RMSE sedikit lebih rendah (102,672.80 dibandingkan 103,210.92). Keunggulan Hybrid pada RMSE relatif kecil dan tidak diikuti oleh perbaikan pada dua metrik lainnya.

**Kesimpulan evaluasi.** Berdasarkan hasil pengujian yang tersedia, SARIMAX menunjukkan performa yang lebih baik secara umum dan lebih konsisten. Hybrid SARIMAX-ANN belum memberikan peningkatan akurasi secara konsisten pada kedua horizon pengujian.

## 8. Diagnostik Residual: ACF, PACF, dan Ljung-Box

ACF dan PACF digunakan untuk melihat pola autokorelasi residual dari model SARIMAX yang dilatih pada skenario pengujian 12 bulan. Artinya, diagnostik ini menggunakan residual data training sebelum 12 observasi terakhir, bukan residual data testing atau residual model Hybrid. Uji Ljung-Box dilakukan pada lag 6, 12, dan 24 dengan hipotesis nol bahwa tidak terdapat autokorelasi hingga lag yang diuji.

<img width="1189" height="690" alt="image" src="https://github.com/user-attachments/assets/7c96004b-25ac-4b94-bccc-b30e17842b43" />


| Lag | Ljung-Box statistic | p-value |
|---:|---:|---:|
| 6 | 2.344751 | 0.885422 |
| 12 | 5.621470 | 0.933949 |
| 24 | 19.786957 | 0.708825 |

Seluruh p-value lebih besar dari 0.05. Dengan demikian, pada taraf signifikansi 5%, tidak terdapat bukti yang cukup untuk menolak hipotesis nol tidak adanya autokorelasi residual pada lag-lag yang diuji. Hasil ini menunjukkan bahwa pola autokorelasi residual yang tersisa tidak signifikan menurut uji Ljung-Box tersebut. Hasil ini tidak dengan sendirinya membuktikan bahwa residual sepenuhnya acak atau berdistribusi normal.

## 9. Peramalan Masa Depan

Setelah evaluasi historis, model dilatih kembali menggunakan seluruh 118 observasi. Notebook menghasilkan proyeksi **36 bulan**, dari **November 2026 sampai Oktober 2029**. Variabel eksogen masa depan dibentuk menggunakan kalender Lebaran yang didefinisikan pada notebook; indikator COVID dan COVID berat bernilai nol pada periode proyeksi. Tabel forecast juga menyimpan kedua indikator tersebut secara terpisah. Kolom `Residual_ANN` merupakan komponen koreksi pada skala logaritmik, bukan jumlah penumpang; hasil jumlah penumpang Hybrid terdapat pada kolom `Hybrid_SARIMAX_ANN`.

<img width="1389" height="590" alt="image" src="https://github.com/user-attachments/assets/7a69042c-258c-46cc-a588-f56b09ea6f37" />

Grafik menampilkan data aktual hingga Oktober 2026 serta proyeksi SARIMAX dan Hybrid SARIMAX-ANN untuk 36 bulan berikutnya. Proyeksi merupakan hasil model berdasarkan asumsi variabel eksogen yang digunakan, bukan kepastian jumlah penumpang di masa depan.

## 10. Kesimpulan

1. SARIMAX digunakan untuk memodelkan pola tren, musiman, dan pengaruh variabel eksogen pada jumlah penumpang domestik Bandara Juanda.
2. ANN digunakan untuk mempelajari residual SARIMAX dengan enam lag residual sebagai input dan ensemble 20 model.
3. Pada pengujian 12 bulan, SARIMAX unggul pada MAPE, RMSE, dan MAE.
4. Pada pengujian 36 bulan, hasil kedua model berimbang: SARIMAX unggul pada MAPE dan MAE, sedangkan Hybrid unggul tipis pada RMSE.
5. Berdasarkan keseluruhan metrik, SARIMAX menunjukkan performa yang lebih konsisten. Penambahan ANN belum menghasilkan peningkatan akurasi yang konsisten pada pengujian ini.
6. Forecast masa depan disusun untuk November 2026–Oktober 2029 dan bergantung pada asumsi variabel eksogen masa depan.

## 11. File Output

Notebook menyimpan hasil berikut dalam format CSV:

| File | Isi |
|---|---|
| `hasil_hybrid_pendek.csv` | Aktual, prediksi SARIMAX, prediksi residual ANN, dan prediksi Hybrid untuk testing 12 bulan |
| `hasil_hybrid_panjang.csv` | Aktual, prediksi SARIMAX, prediksi residual ANN, dan prediksi Hybrid untuk testing 36 bulan |
| `evaluasi_hybrid_sarimax_ann.csv` | Tabel perbandingan metrik evaluasi |
| `forecast_hybrid_sarimax_ann_36bulan.csv` | Hasil forecast masa depan 36 bulan beserta indikator Lebaran, sebelum Lebaran, COVID, dan COVID berat |

## 12. Catatan Reproduksibilitas dan Batasan

- Jalankan seluruh cell notebook secara berurutan agar semua fungsi dan variabel tersedia di runtime.
- Pastikan file CSV dataset berada pada lokasi yang sesuai dengan path pembacaan di notebook.
- Evaluasi testing menggunakan variabel eksogen historis pada periode testing. Oleh karena itu, hasil evaluasi merupakan evaluasi bersyarat pada ketersediaan nilai variabel eksogen tersebut.
- Tanggal Lebaran untuk tahun proyeksi merupakan asumsi kalender yang digunakan dalam notebook dan perlu diverifikasi atau diperbarui ketika informasi resmi tersedia.
- Hasil evaluasi dan proyeksi dapat berubah jika data, parameter, pembagian testing, atau konfigurasi model diperbarui.
- Angka evaluasi dan diagnostik pada README ini merujuk pada output notebook yang diperiksa pada 19 Desember 2026. Perubahan dokumentasi dan penambahan kolom `COVID_Berat` pada tabel forecast tidak mengubah perhitungan model maupun metrik evaluasi. Cell forecast yang tabel outputnya diperbarui perlu dijalankan ulang agar tampilan dan CSV memuat kolom tambahan tersebut. Jika notebook dijalankan ulang dan menghasilkan angka berbeda, tabel, analisis, dan grafik README perlu diperbarui kembali.
