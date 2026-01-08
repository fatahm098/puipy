import streamlit as st
import torch
import torch.nn as nn
from torchvision import transforms
from timm import create_model
from PIL import Image
import numpy as np
import plotly.graph_objects as go
import cv2
from io import BytesIO
from streamlit_webrtc import webrtc_streamer, WebRtcMode, VideoProcessorBase

# ===== PAGE CONFIG =====
st.set_page_config(
    page_title="Emotion Recognition - Real-time",
    page_icon="😊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ===== CUSTOM CSS =====
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 10px;
        text-align: center;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        margin-bottom: 30px;
        text-align: center;
    }
    .result-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 30px;
        border-radius: 15px;
        color: white;
        text-align: center;
        font-size: 2.5rem;
        font-weight: bold;
        margin: 20px 0;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
</style>
""", unsafe_allow_html=True)

# ===== GLOBALS =====
NUM_CLASSES = 7
emotion_names = ['Happy', 'Surprise', 'Sad', 'Anger', 'Disgust', 'Fear', 'Neutral']
emotion_emojis = {
    'Happy': '😊',
    'Surprise': '😮',
    'Sad': '😢',
    'Anger': '😠',
    'Disgust': '🤢',
    'Fear': '😨',
    'Neutral': '😐'
}

# ===== LOAD MODEL =====
@st.cache_resource
def load_model(model_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = create_model("deit_small_patch16_224", pretrained=False, num_classes=NUM_CLASSES)
    checkpoint = torch.load(model_path, map_location=device)

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        checkpoint = checkpoint["model_state_dict"]

    clean_dict = {k.replace("_orig_mod.",""): v for k, v in checkpoint.items()}

    model.load_state_dict(clean_dict)
    model = model.to(device)
    model.eval()
    return model, device

# ===== PREDICT =====
def predict_emotion(model, device, img):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])
    
    tensor = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        out = model(tensor)
        probs = torch.softmax(out, dim=1)[0].cpu().numpy()
        pred = torch.argmax(out, dim=1)[0].item()
    return pred, probs

# ===== DISPLAY RESULTS =====
def display_results(pred, probs):
    name = emotion_names[pred]
    emoji = emotion_emojis[name]
    conf = probs[pred]

    st.markdown(f"""
    <div class="result-box">
        <div style="font-size: 4rem;">{emoji}</div>
        {name} <br>
        <span style="font-size:1.2rem;">Confidence: {conf*100:.2f}%</span>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("📊 Emotion Probabilities")
    fig = go.Figure(data=[
        go.Bar(
            y=emotion_names,
            x=probs,
            orientation="h",
            marker=dict(
                color=probs,
                colorscale="Viridis",
                line=dict(color="white", width=2)
            ),
            text=[f"{p*100:.1f}%" for p in probs],
            textposition="auto"
        )
    ])
    fig.update_layout(height=400)
    st.plotly_chart(fig, use_container_width=True)

# ===== REALTIME VIDEO PROCESSOR =====
class EmotionProcessor(VideoProcessorBase):
    def __init__(self):
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def recv(self, frame):
        img = frame.to_image()
        tensor = self.transform(img).unsqueeze(0).to(device)

        with torch.no_grad():
            out = model(tensor)
            probs = torch.softmax(out, dim=1)[0].cpu().numpy()
            pred = probs.argmax()

        emotion = emotion_names[pred]
        emoji = emotion_emojis[emotion]
        conf = probs[pred] * 100

        img_cv = np.array(img)
        cv2.putText(img_cv, f"{emoji} {emotion} ({conf:.1f}%)",
                    (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.1, (0, 255, 0), 3)

        return av.VideoFrame.from_ndarray(img_cv, format="bgr24")


# ===== MAIN UI =====
def main():
    st.markdown('<div class="main-header">😊 Emotion Recognition App</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Upload / Kamera atau Mode Realtime</div>', unsafe_allow_html=True)

    mode = st.radio("📌 Pilih Mode", ["Upload/Kamera", "Realtime Webcam"])

    with st.sidebar:
        st.header("⚙️ Settings")
        model_path = st.text_input("Model Path", "best_emotion_model.pth")

    global model, device
    model, device = load_model(model_path)

    # =============== MODE UPLOAD ===============
    if mode == "Upload/Kamera":
        col1, col2 = st.columns([1,1])

        with col1:
            st.subheader("📤 Choose Input Image")
            uploaded_image = st.file_uploader("Upload Image", type=["jpg","jpeg","png"])
            camera_image = st.camera_input("Or capture using webcam")
            image = None

            if uploaded_image:
                image = Image.open(uploaded_image).convert("RGB")
                st.image(image, caption="Uploaded Image", use_column_width=True)
            elif camera_image:
                image = Image.open(camera_image).convert("RGB")
                st.image(image, caption="Captured Image", use_column_width=True)
            else:
                st.info("⬆ Upload an image or take a photo")

        with col2:
            st.subheader("🤖 Emotion Prediction")
            if image:
                pred, probs = predict_emotion(model, device, image)
                display_results(pred, probs)
            else:
                st.info("Emotion results will appear here")

    # =============== MODE REALTIME ===============
    else:
        st.subheader("🎥 Realtime Emotion Detection")
        webrtc_streamer(
            key="realtime",
            mode=WebRtcMode.SENDRECV,
            video_processor_factory=EmotionProcessor,
            media_stream_constraints={"video": True, "audio": False},
        )


if __name__ == "__main__":
    main()
