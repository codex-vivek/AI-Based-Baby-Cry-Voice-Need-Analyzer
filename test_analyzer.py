from analyzer import BabyCryAnalyzer
import numpy as np
import os
import soundfile as sf

def test_analyzer():
    print("Testing BabyCryAnalyzer logic...")
    analyzer = BabyCryAnalyzer()
    
    # Create a dummy audio file for testing
    dummy_wav = "test_sample.wav"
    sr = 22050
    duration = 2
    t = np.linspace(0, duration, int(sr * duration))
    # Generate some noise-like signal
    y = np.sin(2 * np.pi * 440 * t) + 0.5 * np.random.randn(len(t))
    sf.write(dummy_wav, y, sr)
    
    print(f"Analyzing dummy file: {dummy_wav}")
    result = analyzer.analyze(dummy_wav)
    
    if result:
        print(f"Analysis successful!")
        print(f"Predicted Label: {result['label']}")
        print(f"Confidence: {result['confidence']}%")
        print(f"Description: {result['description']}")
    else:
        print("Analysis failed.")
    
    # Clean up
    if os.path.exists(dummy_wav):
        os.remove(dummy_wav)

if __name__ == "__main__":
    test_analyzer()
