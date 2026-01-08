import streamlit as st
import torch
import torch.nn as nn
from torchvision import transforms
from timm import create_model
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from io import BytesIO
import cv2
from streamlit_webrtc import webrtc_streamer, WebRtcMode, RTCConfiguration
import av
import threading
from collections import deque

# ===== PAGE CONFIG =====
st.set_page_config(
    page_title="Emotion Recognition AI",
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
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        margin-bottom: 30px;
    }
    .result-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 20px;
        border-radius: 10px;
        color: white;
        text-align: center;
        font-size: 1.5rem;
        font-weight: bold;
        margin: 20px 0;
    }
    .emotion-card {
        background: #f0f2f6;
        padding: 15px;
        border-radius: 8px;
        margin: 10px 0;
    }
</style>
""", unsafe_allow_html=True)

# ===== GLOBALS =====
NUM_CLASSES = 7
emotion_names = ['😊 Happy', '😮 Surprise', '😢 Sad', '😠 Anger', '🤢 Disgust', '😨 Fear', '😐 Neutral']
emotion_list = ['Happy', 'Surprise', 'Sad', 'Anger', 'Disgust', 'Fear', 'Neutral']
emotion_emojis = {
    'Happy': '😊',
    'Surprise': '😮',
    'Sad': '😢',
    'Anger': '😠',
    'Disgust': '🤢',
    'Fear': '😨',
    'Neutral': '😐'
}

# ===== LOAD MODEL (CACHE) =====
@st.cache_resource
def load_model(model_path):
    """Load trained model with caching"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    model = create_model("deit_small_patch16_224", pretrained=False, num_classes=NUM_CLASSES)
    
    try:
        checkpoint = torch.load(model_path, map_location=device)

        # Extract state_dict from common checkpoint formats
        if isinstance(checkpoint, dict):
            if 'model_state_dict' in checkpoint:
                state_dict = checkpoint['model_state_dict']
            elif 'state_dict' in checkpoint:
                state_dict = checkpoint['state_dict']
            else:
                # Maybe the checkpoint itself is already a state_dict
                state_dict = checkpoint
        else:
            state_dict = checkpoint

        # If keys were saved from DataParallel they may be prefixed with 'module.' — strip it
        if isinstance(state_dict, dict):
            new_state = {}
            for k, v in state_dict.items():
                new_key = k
                if k.startswith('module.'):
                    new_key = k[len('module.'):]
                new_state[new_key] = v
            model.load_state_dict(new_state)
        else:
            # If checkpoint isn't a dict-like state dict, try to load directly
            model.load_state_dict(state_dict)
    except Exception as e:
        st.error(
            f"❌ Failed to load model: {e}\n\nMake sure the path is correct and the checkpoint contains a 'state_dict' or 'model_state_dict'."
        )
        st.stop()
    
    model = model.to(device)
    model.eval()
    return model, device

# ===== PREDICT FUNCTION =====
def predict_emotion(model, device, image):
    """Predict emotion from image"""
    
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                            std=[0.229, 0.224, 0.225])
    ])
    
    image_tensor = transform(image).unsqueeze(0).to(device)
    
    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.softmax(outputs, dim=1)[0].cpu().numpy()
        prediction = torch.argmax(outputs, dim=1)[0].item()
    
    return prediction, probabilities

# ===== DISPLAY RESULTS =====
def display_results(prediction, probabilities):
    """Display prediction results"""
    
    emotion_name = emotion_list[prediction]
    confidence = probabilities[prediction]
    
    # Main result
    result_html = f"""
    <div class="result-box">
        {emotion_emojis[emotion_name]} <br>
        <strong>{emotion_name}</strong><br>
        <small>{confidence*100:.2f}% confidence</small>
    </div>
    """
    st.markdown(result_html, unsafe_allow_html=True)
    
    # Bar chart
    fig = go.Figure(data=[
        go.Bar(
            y=emotion_list,
            x=probabilities,
            orientation='h',
            marker=dict(
                color=probabilities,
                colorscale='Viridis',
                showscale=True
            ),
            text=[f"{p*100:.2f}%" for p in probabilities],
            textposition='auto',
        )
    ])
    
    fig.update_layout(
        title="Emotion Probability Distribution",
        xaxis_title="Probability",
        yaxis_title="Emotion",
        height=400,
        showlegend=False,
        margin=dict(l=150)
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Metrics
    cols = st.columns(len(emotion_list))
    for i, col in enumerate(cols):
        with col:
            emoji = emotion_emojis[emotion_list[i]]
            prob = probabilities[i]
            st.metric(
                label=f"{emoji} {emotion_list[i]}",
                value=f"{prob*100:.1f}%"
            )

# ===== MAIN APP =====
def main():
    # Header
    st.markdown('<div class="main-header">😊 Emotion Recognition AI</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Analyze facial expressions using Deep Learning (DeiT-ViT)</div>', unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Settings")
        
        model_path = st.text_input(
            "Model Path",
            value="best_emotion_model (2).pth",
            help="Path to your trained model (.pth file)"
        )
        
        st.markdown("---")
        st.subheader("📊 Model Info")
        st.info("""
        **Architecture:** DeiT Small (Vision Transformer)
        
        **Classes:** 7 emotions
        - 😊 Happy
        - 😮 Surprise  
        - 😢 Sad
        - 😠 Anger
        - 🤢 Disgust
        - 😨 Fear
        - 😐 Neutral
        
        **Training Dataset:** 56,613 images
        
        **Test Accuracy:** 66.88%
        """)
        
        st.markdown("---")
        st.subheader("ℹ️ How to Use")
        st.write("""
        1. **Choose Input Method** - Camera, Upload, or URL
        2. **Get Prediction** - Model analyzes the emotion
        3. **View Results** - See confidence scores
        
        **Tips for best results:**
        - Use clear, well-lit photos
        - Make sure face is clearly visible
        - Close-up face photos work best
        """)
    
    # Main tabs
    tab1, tab2, tab3, tab4 = st.tabs(["📷 Live Camera", "📸 Upload Image", "🌐 URL Image", "📊 Info"])
    
    with tab1:
        st.subheader("📷 Live Camera Stream")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("Press **Start** to begin camera stream")
            
            # Load model once
            model, device = load_model(model_path)
            
            # Camera input
            camera_image = st.camera_input("Take a picture", key="camera")
            
            if camera_image:
                # Convert to PIL
                image = Image.open(camera_image).convert('RGB')
                
                # Predict
                with st.spinner("Analyzing emotion..."):
                    prediction, probabilities = predict_emotion(model, device, image)
                
                st.success("✅ Analysis complete!")
        
        with col2:
            if camera_image:
                st.subheader("Results")
                display_results(prediction, probabilities)
    
    with tab2:
        st.subheader("📸 Upload Image File")
        
        col1, col2 = st.columns(2)
        
        with col1:
            uploaded_file = st.file_uploader("Choose image file", type=['jpg', 'jpeg', 'png', 'gif', 'bmp'])
            
            if uploaded_file:
                image = Image.open(uploaded_file).convert('RGB')
                st.image(image, caption="Uploaded Image", use_column_width=True)
                
                if st.button("Analyze Emotion", key="upload_btn"):
                    model, device = load_model(model_path)
                    
                    with st.spinner("Analyzing emotion..."):
                        prediction, probabilities = predict_emotion(model, device, image)
                    
                    st.success("✅ Analysis complete!")
        
        with col2:
            if uploaded_file and 'prediction' in locals():
                st.subheader("Results")
                display_results(prediction, probabilities)
    
    with tab3:
        st.subheader("🌐 Image from URL")
        
        col1, col2 = st.columns(2)
        
        with col1:
            image_url = st.text_input("Enter image URL")
            
            if image_url:
                try:
                    import requests
                    response = requests.get(image_url, timeout=5)
                    image = Image.open(BytesIO(response.content)).convert('RGB')
                    st.image(image, caption="Image from URL", use_column_width=True)
                    
                    if st.button("Analyze Emotion", key="url_btn"):
                        model, device = load_model(model_path)
                        
                        with st.spinner("Analyzing emotion..."):
                            prediction, probabilities = predict_emotion(model, device, image)
                        
                        st.success("✅ Analysis complete!")
                
                except Exception as e:
                    st.error(f"❌ Failed to load image: {e}")
        
        with col2:
            if image_url and 'prediction' in locals():
                st.subheader("Results")
                display_results(prediction, probabilities)
    
    with tab4:
        st.subheader("📊 Model Information")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("### 🏗️ Architecture")
            st.write("""
            - **Type:** Vision Transformer (ViT)
            - **Model:** DeiT Small
            - **Parameters:** 22M
            - **Input Size:** 224x224
            - **Output Classes:** 7
            """)
        
        with col2:
            st.markdown("### 📈 Performance")
            st.write("""
            - **Overall Accuracy:** 66.88%
            - **Best Class:** Happy (85.8%)
            - **Dataset Size:** 56,613 images
            - **Training Epochs:** 37
            - **Training Time:** ~3 hours
            """)
        
        with col3:
            st.markdown("### ⚠️ Limitations")
            st.write("""
            - Works best with clear expressions
            - Struggles with masked faces
            - Varies by image quality
            - Emotions are subjective
            - May confuse similar emotions
            """)
        
        st.markdown("---")
        st.subheader("🎯 Class Performance")
        
        class_accs = [85.80, 59.87, 80.81, 56.20, 48.72, 43.36, 84.11]
        
        fig = go.Figure(data=[
            go.Bar(
                x=emotion_list,
                y=class_accs,
                marker=dict(
                    color=class_accs,
                    colorscale='RdYlGn',
                    showscale=True,
                    cmin=40,
                    cmax=90
                ),
                text=[f"{acc:.1f}%" for acc in class_accs],
                textposition='auto',
            )
        ])
        
        fig.update_layout(
            title="Per-Class Test Accuracy",
            xaxis_title="Emotion",
            yaxis_title="Accuracy (%)",
            height=400,
            showlegend=False,
            yaxis=dict(range=[0, 100])
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #666; padding: 20px;">
        <p><strong>Emotion Recognition AI</strong> | Built with Streamlit & PyTorch</p>
        <p>For academic and research purposes</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()