import gradio as gr
import tensorflow as tf

MODEL_PATH = "improved_cnn.keras"
THRESHOLD = 0.236  # From the latest Colab GPU run (README benchmark run used 0.1851)

model = tf.keras.models.load_model(MODEL_PATH, compile=False)

def detect(image):
    if image is None:
        return "Please upload an image first."
    img = tf.image.resize(image, (128, 128), method="area")
    img = tf.cast(img, tf.uint8)
    prob = float(model.predict(img[None], verbose=0)[0, 0])
    result = "🔴 Parasitized (مصابة)" if prob >= THRESHOLD else "🟢 Uninfected (سليمة)"
    return f"{result}\n\nScore: {prob:.1%} (threshold: {THRESHOLD:.1%})"

demo = gr.Interface(
    fn=detect,
    inputs=gr.Image(type="numpy", image_mode="RGB"),
    outputs=gr.Textbox(label="Result"),
    title="Malaria Detection",
    description="Educational demo only — not a medical diagnostic tool.",
)

if __name__ == "__main__":
    demo.launch()
