import librosa
import numpy as np
import imageio_ffmpeg
import io
import subprocess

def load_audio(file_path):
    """
    Loads audio from a file, supporting .wav, .mp3, and .m4a.
    Returns:
        y (np.ndarray): Audio time series.
        sr (int): Sampling rate.
    """
    try:
        if file_path.lower().endswith('.m4a'):
            ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
            command = [ffmpeg_exe, '-i', file_path, '-f', 'wav', '-v', 'quiet', '-']
            process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            stdout, stderr = process.communicate() 
            if process.returncode != 0:
                print(f"FFmpeg error for {file_path}: {stderr.decode()}")
                return None, None       
            wav_io = io.BytesIO(stdout)
            y, sr = librosa.load(wav_io, sr=None)
        else:
            y, sr = librosa.load(file_path, sr=None)
        if y is not None and len(y) > 0:
            y = librosa.util.normalize(y)
            y, _ = librosa.effects.trim(y, top_db=30)
            y = librosa.effects.preemphasis(y)
        return y, sr
    except Exception as e:
        print(f"Error loading {file_path}: {e}")
        return None, None

def extract_features(file_path):
    """
    Extracts MFCC features from an audio file.
    Args:
        file_path (str): Path to the audio file.
    Returns:
        np.array: Mean MFCC features.
    """
    y, sr = load_audio(file_path)
    if y is None:
        return None  
    try:
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
        mfccs = mfccs[12:, :]
        delta_mfccs = librosa.feature.delta(mfccs)
        delta2_mfccs = librosa.feature.delta(mfccs, order=2)
        combined_features = np.hstack([
            np.mean(mfccs.T, axis=0),
            np.std(mfccs.T, axis=0),
            np.mean(delta_mfccs.T, axis=0),
            np.std(delta_mfccs.T, axis=0),
            np.mean(delta2_mfccs.T, axis=0),
            np.std(delta2_mfccs.T, axis=0)
        ])
        return combined_features
    except Exception as e:
        print(f"Error extracting features from {file_path}: {e}")
        return None
