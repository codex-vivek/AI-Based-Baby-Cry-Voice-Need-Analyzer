import streamlit as st
import librosa
import numpy as np
import matplotlib.pyplot as plt
import os
from analyzer import BabyCryAnalyzer
import time
import plotly.graph_objects as go
from streamlit_mic_recorder import mic_recorder
import io
from datetime import datetime

# Page Configuration
st.set_page_config(
    page_title="BabyVoice AI - Cry & Need Analyzer",
    page_icon="👶",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
<style>
    .main {
        background-color: #f8f9fa;
    }
    .stButton>button {
        width: 100%;
        border-radius: 20px;
        height: 3em;
        background-color: #4BC6FF;
        color: white;
    }
    .result-card {
        padding: 20px;
        border-radius: 15px;
        background-color: white;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        margin-bottom: 20px;
        border-left: 5px solid #4BC6FF;
    }
    .confidence-meter {
        font-weight: bold;
        color: #4BC6FF;
    }
    h1, h2, h3 {
        color: #2c3e50;
    }
</style>
""", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.image("https://img.icons8.com/clouds/200/baby.png")
    st.title("BabyVoice AI")
    st.markdown("---")
    st.write("🤖 **AI-Based Decision Support**")
    st.write("This tool analyzes baby cries to help parents understand potential needs.")
    st.info("⚠️ **Note:** This is not a medical diagnostic tool. Always consult a pediatrician for health concerns.")

# Main Dashboard
st.title("👶 Baby Cry & Voice Need Analyzer")
st.markdown("Upload a baby's cry recording or use a sample to get AI-based insights.")

col1, col2 = st.columns([1, 1.5])

with col1:
    st.subheader("📁 Input Source")
    
    input_type = st.radio("Choose Input Type:", ["Upload Audio", "Record Live", "Load from History"], horizontal=True)
    
    audio_data = None
    original_extension = "wav"
    
    if input_type == "Upload Audio":
        uploaded_file = st.file_uploader("Upload Audio (WAV/MP3/M4A/OGG)", type=["wav", "mp3", "m4a", "ogg"])
        if uploaded_file is not None:
            audio_data = uploaded_file.read()
            original_extension = uploaded_file.name.split(".")[-1]
    
    elif input_type == "Record Live":
        st.write("Click to start/stop recording:")
        recorded_audio = mic_recorder(
            start_prompt="⏺️ Start Recording",
            stop_prompt="⏹️ Stop Recording",
            key='recorder'
        )
        if recorded_audio:
            audio_data = recorded_audio['bytes']
            original_extension = "wav"
            st.success("Recording captured!")
            
    else: # Load from History
        if not os.path.exists("recordings"):
            os.makedirs("recordings")
        
        history_files = sorted(os.listdir("recordings"), reverse=True)
        if history_files:
            selected_file = st.selectbox("Select a past recording:", history_files)
            if selected_file:
                with open(os.path.join("recordings", selected_file), "rb") as f:
                    audio_data = f.read()
                original_extension = selected_file.split(".")[-1]
                st.info(f"Loaded: {selected_file}")
        else:
            st.warning("No recordings found in history.")
    
    st.markdown("---")
    st.subheader("💡 Analysis Results")
    
    if audio_data is not None:
        # Save to recordings folder with unique timestamp (if not loading from history)
        if input_type != "Load from History":
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"recording_{timestamp}.{original_extension}"
            save_path = os.path.join("recordings", filename)
            
            with open(save_path, "wb") as f:
                f.write(audio_data)
        else:
            # If loading from history, use the already existing path
            save_path = os.path.join("recordings", selected_file)
            filename = selected_file # For the success message
        
        analyzer = BabyCryAnalyzer()
        
        with st.spinner("Analyzing audio patterns..."):
            time.sleep(1.5) # Simulate processing
            result = analyzer.analyze(save_path)
            y, sr = analyzer.get_signal_stats(save_path)
            
        if input_type != "Load from History":
            st.success(f"File saved to: recordings/{filename}")
        else:
            st.success(f"Loaded from history: {filename}")
            
        if result:
            st.markdown(f"""
            <div class="result-card">
                <h3>Predicted Need: <span style="color:#4BC6FF;">{result['label']}</span></h3>
                <p><b>Confidence:</b> <span class="confidence-meter">{result['confidence']}%</span></p>
                <p><b>Observation:</b> {result['description']}</p>
                <hr>
                <p><b>Recommended Action:</b><br>{result['action']}</p>
            </div>
            """, unsafe_allow_html=True)
            
            # Confidence Gauge
            fig = go.Figure(go.Indicator(
                mode = "gauge+number",
                value = result['confidence'],
                domain = {'x': [0, 1], 'y': [0, 1]},
                title = {'text': "Analysis Confidence (%)"},
                gauge = {
                    'axis': {'range': [0, 100]},
                    'bar': {'color': "#4BC6FF"},
                    'steps' : [
                        {'range': [0, 50], 'color': "lightgray"},
                        {'range': [50, 80], 'color': "gray"}],
                    'threshold' : {'line': {'color': "red", 'width': 4}, 'thickness': 0.75, 'value': 90}
                }
            ))
            fig.update_layout(height=250, margin=dict(l=20, r=20, t=50, b=20))
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.error("Could not analyze the audio. Please ensure it's a clear recording.")
    else:
        st.info("Please upload an audio file to begin analysis.")

with col2:
    st.subheader("📊 Audio Visualizations")
    if audio_data is not None:
        # Show Waveform
        st.write("**Waveform Analysis**")
        fig_wave, ax_wave = plt.subplots(figsize=(10, 4))
        librosa.display.waveshow(y, sr=sr, ax=ax_wave, color="#4BC6FF")
        ax_wave.set_title("Audio Signal Waveform")
        st.pyplot(fig_wave)
        
        # Show Spectrogram
        st.write("**Frequency Spectrogram**")
        fig_spec, ax_spec = plt.subplots(figsize=(10, 4))
        D = librosa.amplitude_to_db(np.abs(librosa.stft(y)), ref=np.max)
        img = librosa.display.specshow(D, y_axis='linear', x_axis='time', sr=sr, ax=ax_spec, cmap='magma')
        plt.colorbar(img, ax=ax_spec, format="%+2.f dB")
        ax_spec.set_title("Frequency over Time")
        st.pyplot(fig_spec)
        
        st.audio(audio_data, format='audio/wav')
    else:
        st.write("Visualizations will appear here after uploading an audio file.")
        # Placeholder image
        st.image("https://img.icons8.com/bubbles/500/audio-wave.png", width=400)

st.markdown("---")
# Footer
st.markdown("""
<div style="text-align: center; color: #7f8c8d;">
    <p>© 2026 BabyVoice AI | Built with Streamlit & Machine Learning</p>
</div>
""", unsafe_allow_html=True)
