
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

st.set_page_config(
    page_title="SmartCafe AI",
    page_icon="☕",
    layout="wide"
)

st.title("☕ SmartCafe AI")
st.subheader("Smart Sales & Inventory Management")
st.write("Dashboard analisis penjualan dan rekomendasi stok cafe.")

st.divider()

# SIDEBAR
st.sidebar.title("SmartCafe AI")
menu = st.sidebar.radio(
    "Menu Navigasi",
    [
        "Dashboard",
        "Analisis Penjualan",
        "Prediksi Permintaan",
        "Rekomendasi Stok"
    ]
)

st.sidebar.info("SmartCafe AI - Cafe Management System")

# UPLOAD DATA
st.subheader("📂 Upload Data Penjualan")

uploaded_file = st.file_uploader(
    "Upload file CSV penjualan cafe",
    type=["csv"]
)

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

    st.success("Data berhasil diunggah!")

    st.write("Preview Data")
    st.dataframe(df.head(), use_container_width=True)

    st.divider()

    st.subheader("Pengaturan Kolom")

    columns = list(df.columns)

    col1, col2 = st.columns(2)

    with col1:
        product_col = st.selectbox(
            "Kolom Nama Produk",
            columns
        )

    with col2:
        quantity_col = st.selectbox(
            "Kolom Jumlah Terjual",
            columns
        )

    date_col = st.selectbox(
        "Kolom Tanggal",
        ["Tidak tersedia"] + columns
    )

    df[quantity_col] = pd.to_numeric(
        df[quantity_col], errors="coerce"
    )

    df = df.dropna(subset=[quantity_col])

    if df.empty:
        st.error("Data jumlah penjualan tidak valid.")

    else:
        total_sales = df[quantity_col].sum()
        total_transactions = len(df)
        total_products = df[product_col].nunique()

        st.divider()

        if menu == "Dashboard":
            st.header("📊 Dashboard Penjualan")

            c1, c2, c3 = st.columns(3)

            c1.metric("Total Produk Terjual", f"{total_sales:,.0f}")
            c2.metric("Jumlah Transaksi", f"{total_transactions:,}")
            c3.metric("Jenis Produk", f"{total_products:,}")

            product_sales = (
                df.groupby(product_col)[quantity_col]
                .sum()
                .sort_values(ascending=False)
            )

            st.subheader("Produk Terlaris")

            st.bar_chart(product_sales)

            st.subheader("Data Penjualan")
            st.dataframe(df, use_container_width=True)

        elif menu == "Analisis Penjualan":
            st.header("📈 Analisis Penjualan")

            product_sales = (
                df.groupby(product_col)[quantity_col]
                .sum()
                .sort_values(ascending=False)
            )

            st.subheader("Total Penjualan per Produk")
            st.bar_chart(product_sales)

            st.subheader("Ringkasan Penjualan")

            st.write(
                "Produk paling laris:",
                product_sales.index[0]
            )

            st.write(
                "Jumlah terjual:",
                f"{product_sales.iloc[0]:,.0f}"
            )

        elif menu == "Prediksi Permintaan":
            st.header("🤖 Prediksi Permintaan Produk")

            if date_col == "Tidak tersedia":
                st.warning(
                    "Data tanggal diperlukan untuk prediksi berdasarkan waktu."
                )

            else:
                prediction_df = df.copy()

                prediction_df[date_col] = pd.to_datetime(
                    prediction_df[date_col],
                    errors="coerce"
                )

                prediction_df = prediction_df.dropna(
                    subset=[date_col]
                )

                if prediction_df.empty:
                    st.error("Format tanggal tidak valid.")

                else:
                    product_list = prediction_df[
                        product_col
                    ].unique()

                    selected_product = st.selectbox(
                        "Pilih Produk",
                        product_list
                    )

                    product_data = prediction_df[
                        prediction_df[product_col] == selected_product
                    ].copy()

                    daily = (
                        product_data
                        .groupby(
                            product_data[date_col].dt.date
                        )[quantity_col]
                        .sum()
                        .reset_index()
                    )

                    daily.columns = ["Tanggal", "Jumlah"]

                    daily = daily.sort_values("Tanggal")

                    if len(daily) >= 2:
                        X = np.arange(len(daily)).reshape(-1, 1)
                        y = daily["Jumlah"].values

                        model = LinearRegression()
                        model.fit(X, y)

                        future_X = np.array(
                            [[len(daily)]]
                        )

                        prediction = max(
                            0,
                            model.predict(future_X)[0]
                        )

                        st.metric(
                            "Prediksi Permintaan Berikutnya",
                            f"{prediction:.0f} unit"
                        )

                        st.line_chart(
                            daily.set_index("Tanggal")
                        )

                        st.caption(
                            "Prediksi sederhana menggunakan regresi linear "
                            "berdasarkan data historis."
                        )

                    else:
                        st.warning(
                            "Minimal diperlukan dua tanggal penjualan berbeda."
                        )

        elif menu == "Rekomendasi Stok":
            st.header("📦 Rekomendasi Persediaan Stok")

            lead_time = st.number_input(
                "Waktu pengadaan stok (hari)",
                min_value=1,
                max_value=30,
                value=3
            )

            safety_days = st.number_input(
                "Cadangan stok (hari)",
                min_value=0,
                max_value=30,
                value=2
            )

            stock_data = (
                df.groupby(product_col)[quantity_col]
                .sum()
                .reset_index()
            )

            stock_data["Rata-rata Terjual"] = (
                stock_data[quantity_col] / 30
            )

            stock_data["Rekomendasi Stok"] = np.ceil(
                stock_data["Rata-rata Terjual"]
                * (lead_time + safety_days)
            ).astype(int)

            stock_data = stock_data.rename(
                columns={quantity_col: "Total Terjual"}
            )

            st.dataframe(
                stock_data,
                use_container_width=True
            )

            st.caption(
                "Perhitungan menggunakan asumsi data penjualan "
                "mewakili 30 hari terakhir. Sesuaikan periode data "
                "agar rekomendasi lebih akurat."
            )

else:
    st.info(
        "Silakan upload file CSV untuk mulai menggunakan "
        "fitur SmartCafe AI."
    )

    st.write("### Fitur SmartCafe AI")

    c1, c2 = st.columns(2)

    c1.write("📊 Dashboard Penjualan")
    c1.write("📈 Analisis Produk Terlaris")

    c2.write("🤖 Prediksi Permintaan")
    c2.write("📦 Rekomendasi Persediaan Stok")
