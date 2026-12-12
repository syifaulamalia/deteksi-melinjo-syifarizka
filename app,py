import json
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

st.set_page_config(page_title="Deteksi Kematangan Melinjo Aceh", page_icon="🌿", layout="centered")

# Sidebar Identitas Tim (sesuai contoh aplikasi)
with st.sidebar:
    st.markdown("### 👩‍💻 Tim Developer")
    st.markdown("""
    **Kelompok 8**
    1. **Syifaul Amalia**
    2. **Riska Aulia**
    """)
    st.markdown("---")
    st.info("**Tugas Besar Pengolahan Citra**\n\nTeknik Informatika\nUniversitas Jabal Ghafur")

@st.cache_resource
def load_assets():
    model = tf.keras.models.load_model("model_melinjo.keras")
    with open("class_names.json", "r") as f:
        classes = json.load(f)
    return model, classes

model, class_names = load_assets()

# Halaman Utama
st.title("🌿 Deteksi Kematangan Buah Melinjo Aceh")
st.write("Unggah foto buah melinjo (Mentah, Setengah Matang, atau Matang), dan AI akan mendeteksi tingkat kematangannya berdasarkan citra warna!")

uploaded_file = st.file_uploader("Pilih foto buah melinjo...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Foto yang diunggah", use_container_width=True)

    with st.spinner("Menganalisis tingkat kematangan..."):
        img_resized = image.resize((224, 224))
        img_array = np.expand_dims(np.array(img_resized, dtype=np.float32), axis=0)
        preds = model.predict(img_array)[0]
        pred_idx = int(np.argmax(preds))
        pred_label = class_names[pred_idx]
        confidence = float(preds[pred_idx]) * 100

    st.success(f"**Hasil Deteksi:** {pred_label} ({confidence:.2f}%)")

    # Detail probabilitas tiap kelas
    st.subheader("Detail Probabilitas")
    for cls, prob in zip(class_names, preds):
        st.write(f"**{cls}**: {prob*100:.2f}%")
        st.progress(float(prob))
