import streamlit as st
import joblib
import numpy as np
from PIL import Image
import tensorflow
from keras.preprocessing import image

# Page title
st.set_page_config(page_title="Image Classification App")

st.title("Cat vs Dog Classification")


# Load trained model
@st.cache_resource
def load_model():
    model = joblib.load(open("MY_Model.pk1", "rb"))
    return model


model = load_model()

# Image upload
uploaded_file = st.file_uploader("Upload Image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_column_width=True)

    # Preprocessing
    image = image.resize((224, 224))
    image = np.array(image) / 255.0

    if image.shape[-1] == 4:
        image = image[:, :, :3]

    image = np.expand_dims(image, axis=0)

    # Prediction
    prediction = model.predict(image)

    if prediction > 0.5:
        st.success("Dog")
    else:
        st.warning("cat")

    st.subheader("Prediction Result")
