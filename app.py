import streamlit as st
import numpy as np

st.set_page_config(
    page_title="Penyelesaian SPL",
    page_icon="🚗",
    layout="wide"
)

st.title("Sistem Persamaan Linear Arus Kendaraan")
st.subheader("Metode Gauss-Jordan")

st.write(
    "Aplikasi ini digunakan untuk menghitung keseimbangan "
    "arus kendaraan pada persimpangan 5 lengan."
)

# Data arus kendaraan
data = np.array([
    [0, 50, 20, 30, 70],
    [100, 0, 40, 60, 80],
    [90, 110, 0, 200, 120],
    [130, 140, 270, 0, 150],
    [160, 210, 180, 190, 0]
], dtype=float)

st.subheader("1. Data Arus Kendaraan")

st.write("Baris menunjukkan asal dan kolom menunjukkan tujuan.")

st.dataframe(data, use_container_width=True)

# Menghitung arus masuk dan keluar
arus_keluar = np.sum(data, axis=1)
arus_masuk = np.sum(data, axis=0)

# Selisih arus
b = arus_keluar - arus_masuk

st.subheader("2. Menghitung Arus Masuk dan Keluar")

hasil = {
    "Lengan": [1, 2, 3, 4, 5],
    "Arus Masuk": arus_masuk,
    "Arus Keluar": arus_keluar,
    "Selisih": b
}

st.dataframe(hasil, use_container_width=True)

# Matriks koefisien
A = np.array([
    [1, -1, 0, 0, 0],
    [0, 1, -1, 0, 0],
    [0, 0, 1, -1, 0],
    [0, 0, 0, 1, -1],
    [1, 1, 1, 1, 1]
], dtype=float)

# Metode Gauss-Jordan
def gauss_jordan(A, b):
    n = len(b)

    M = np.column_stack((A, b))

    for i in range(n):

        # Pivoting
        pivot = i + np.argmax(np.abs(M[i:, i]))

        if abs(M[pivot, i]) < 1e-10:
            return None, M

        M[[i, pivot]] = M[[pivot, i]]

        # Membuat pivot menjadi 1
        M[i] = M[i] / M[i, i]

        # Membuat elemen lain menjadi 0
        for j in range(n):
            if j != i:
                faktor = M[j, i]
                M[j] = M[j] - faktor * M[i]

    return M[:, -1], M


st.subheader("3. Penyelesaian Metode Gauss-Jordan")

st.write("Matriks koefisien A:")
st.write(A)

st.write("Vektor konstanta b:")
st.write(b)

if st.button("Hitung Penyelesaian"):

    solusi, matriks_akhir = gauss_jordan(A, b)

    if solusi is None:
        st.error(
            "Matriks tidak memiliki solusi tunggal. "
            "Periksa konsistensi sistem persamaan."
        )

    else:
        st.write("Matriks hasil Gauss-Jordan:")
        st.dataframe(matriks_akhir)

        st.success("Perhitungan berhasil!")

        st.subheader("4. Hasil Penyelesaian")

        for i, nilai in enumerate(solusi):
            st.write(f"x{i+1} = {nilai:.2f}")

        st.subheader("5. Kesimpulan")

        st.write(
            "Metode Gauss-Jordan digunakan untuk mengubah "
            "matriks augmented menjadi bentuk eselon baris tereduksi."
        )
