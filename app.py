import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

st.set_page_config(page_title="CIFAR-10 Image Classification", layout="centered")

# Title and Description
st.title("CIFAR-10 Image Classification with CNN")
st.write("Upload an image, and the CNN model will predict which of the 10 classes it belongs to.")

class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer',
               'dog', 'frog', 'horse', 'ship', 'truck']

# Load the model
@st.cache_resource
def load_model():
    return tf.keras.models.load_model('cnn_model.h5')

try:
    model = load_model()
    st.success("Model loaded successfully!")
except Exception as e:
    st.error(f"Error loading model. Please ensure 'cnn_model.h5' exists in the directory. Error: {e}")
    st.stop()

# Image upload
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    # Display the uploaded image
    image = Image.open(uploaded_file)
    st.image(image, caption='Uploaded Image', use_container_width=True)
    
    st.write("Classifying...")
    
    # Preprocess the image
    image = image.resize((32, 32)) # Resize to CIFAR-10 expected input
    image_array = np.array(image)
    
    # Ensure image has 3 channels (RGB)
    if len(image_array.shape) == 2: # Grayscale image
        image_array = np.stack((image_array,)*3, axis=-1)
    elif image_array.shape[2] == 4: # RGBA image
        image_array = image_array[:, :, :3]
        
    image_array = image_array / 255.0 # Normalize
    image_array = np.expand_dims(image_array, axis=0) # Add batch dimension
    
    # Prediction
    predictions = model.predict(image_array)
    score = tf.nn.softmax(predictions[0])
    
    predicted_class = class_names[np.argmax(score)]
    confidence = 100 * np.max(score)
    
    st.subheader(f"Prediction: **{predicted_class.capitalize()}**")
    st.write(f"Confidence: **{confidence:.2f}%**")
    
    # Display probabilities bar chart
    st.write("### Class Probabilities")
    st.bar_chart(dict(zip(class_names, score.numpy())))
