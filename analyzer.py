import librosa
import numpy as np
import os
import sys
import imageio_ffmpeg
import subprocess
import tempfile

class BabyCryAnalyzer:
    def __init__(self):
        # In a real-world scenario, we would load a pre-trained model here.
        # For this demo, we will use a sophisticated feature-based heuristic
        # combined with a simulated classifier to demonstrate the concept.
        self.categories = {
            0: {"label": "Hungry", "description": "Short, repetitive cries that often follow a rhythm.", "action": "Offer feeding, check if it's been long since the last meal."},
            1: {"label": "Sleepy", "description": "Whiny or nasal cry, often accompanied by rubbing eyes.", "action": "Try soothing the baby to sleep in a dark, quiet room."},
            2: {"label": "Discomfort", "description": "Intermittent, fussy cries. Could mean a wet diaper or too hot/cold.", "action": "Check diaper, skin temperature, and clothing comfort."},
            3: {"label": "Pain", "description": "Sudden, loud, or high-pitched cry. Intense and piercing.", "action": "Check for physical signs of pain, gas, or illness. Consult a doctor if persistent."},
            4: {"label": "Attention", "description": "Fussy, 'fake' cry that stops when picked up.", "action": "Spend some quality time, play, or give a gentle hug."}
        }

    def _load_audio(self, audio_path, duration=10):
        """
        Robust audio loading using imageio-ffmpeg as a fallback converter.
        """
        # Try direct loading first (works for WAV)
        try:
            return librosa.load(audio_path, duration=duration)
        except Exception:
            # Fallback: Convert to WAV using imageio-ffmpeg binary
            try:
                ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                    tmp_path = tmp.name
                
                # Command: ffmpeg -i input -t duration -ar 22050 -y output.wav
                cmd = [
                    ffmpeg_exe, "-i", audio_path, 
                    "-t", str(duration), 
                    "-ar", "22050", 
                    "-ac", "1", 
                    "-y", tmp_path
                ]
                subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
                
                y, sr = librosa.load(tmp_path)
                
                # Clean up temp file
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
                    
                return y, sr
            except Exception as e:
                print(f"Failed to load/convert audio: {e}")
                raise e

    def extract_features(self, audio_path):
        """
        Extract MFCC features from an audio file.
        """
        try:
            y, sr = self._load_audio(audio_path, duration=10) # Load up to 10 seconds
            # Extract MFCCs
            mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
            # Average MFCCs across time
            mfccs_scaled = np.mean(mfccs.T, axis=0)
            
            # Additional features for better simulation
            spectral_centroid = np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))
            zero_crossing_rate = np.mean(librosa.feature.zero_crossing_rate(y=y))
            # MFCC Variance can indicate rhythmic vs erratic cries
            mfcc_var = np.var(mfccs.T, axis=0)
            
            return mfccs_scaled, spectral_centroid, zero_crossing_rate, mfcc_var
        except Exception as e:
            print(f"Error extracting features: {e}")
            return None

    def analyze(self, audio_path):
        """
        Analyze the audio and return the predicted need with confidence.
        """
        features = self.extract_features(audio_path)
        if features is None:
            return None

        mfccs, centroid, zcr, mfcc_var = features
        
        # Refined Heuristic rules for better category diversity:
        # High centroid + high ZCR -> Intense Pain
        # Higher centroid -> Discomfort
        # Low centroid + low energy -> Sleepy
        # Mid-range + rhythmic (low variance) -> Hungry
        # Mid-range + varied -> Attention
        
        if centroid > 3000:
            pred_idx = 3 # Pain
            confidence = 0.85 + (centroid / 10000)
        elif centroid > 2200:
            pred_idx = 2 # Discomfort
            confidence = 0.70 + (zcr * 5)
        elif centroid < 1400:
            pred_idx = 1 # Sleepy
            confidence = 0.82 - (centroid / 6000)
        else:
            # Distinguish Hungry vs Attention based on MFCC stability (variance)
            # Hungry babies tend to have more rhythmic/stable "neh" sounds
            if np.mean(mfcc_var) < 150:
                pred_idx = 0 # Hungry
                confidence = 0.75 + (np.abs(mfccs[0]) / 200)
            else:
                pred_idx = 4 # Attention
                confidence = 0.65 + (np.abs(mfccs[1]) / 100)

        # Normalize confidence
        confidence = min(max(confidence, 0.4), 0.98)
        
        result = self.categories[pred_idx].copy()
        result["confidence"] = round(confidence * 100, 2)
        
        return result

    def get_signal_stats(self, audio_path):
        """Returns signal stats for visualization"""
        y, sr = self._load_audio(audio_path, duration=10)
        return y, sr
