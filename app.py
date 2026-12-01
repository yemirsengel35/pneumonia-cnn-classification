import cv2
import numpy as np
import tensorflow as tf
import gradio as gr

loaded_model = tf.keras.models.load_model("pneumonia_cnn_model.keras")

def classify_xray(img):
    if img is None:
        return "Please upload an image", {}
    if len(img.shape) == 3 and img.shape[2] == 4:
        gray = cv2.cvtColor(img, cv2.COLOR_RGBA2GRAY)
    elif len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    else:
        gray = img
    resized = cv2.resize(gray, (128, 128))
    normalized = resized.astype(np.float32) / 255.0
    input_batch = np.expand_dims(normalized, axis=(0, -1))
    prob_pneumonia = float(loaded_model.predict(input_batch, verbose=0)[0][0])
    prob_normal = 1.0 - prob_pneumonia
    predicted_class = "Pneumonia" if prob_pneumonia >= 0.5 else "Normal"
    probabilities = {"Pneumonia": prob_pneumonia, "Normal": prob_normal}
    return predicted_class, probabilities

def clear_fields():
    return None, "", None

with gr.Blocks() as app:
    gr.Markdown("<h2>Pneumonia Classification Using Customized CNN</h2>")
    gr.Markdown("Upload a chest X-ray image in JPG, JPEG, or PNG format to classify it as Normal or Pneumonia using our customized CNN model.")
    with gr.Row():
        with gr.Column():
            image_input = gr.Image(type="numpy", label="Upload Chest X-Ray Image")
            with gr.Row():
                classify_btn = gr.Button("Classify Image", variant="primary")
                clear_btn = gr.Button("Clear")
        with gr.Column():
            pred_output = gr.Textbox(label="Predicted Category")
            prob_output = gr.Label(num_top_classes=2, label="Class-wise Probability Scores")
    gr.Examples(
        examples=[["sample_normal.png"], ["sample_pneumonia.png"]],
        inputs=image_input
    )
    gr.Markdown("**Medical Disclaimer:** This application is for academic and research use only and is not a medical diagnostic tool. Do not upload images containing private patient information.")
    classify_btn.click(fn=classify_xray, inputs=image_input, outputs=[pred_output, prob_output])
    clear_btn.click(fn=clear_fields, inputs=None, outputs=[image_input, pred_output, prob_output])

app.launch()
