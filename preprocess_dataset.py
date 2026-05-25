import os
import librosa
import numpy as np
import soundfile as sf
import subprocess
import io
import imageio_ffmpeg
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm

# Configuration
INPUT_DIR = "dataset"
OUTPUT_DIR = "dataset_cleaned"
TARGET_SR = 22050
TOP_DB = 20  # Threshold for silence trimming

def create_dir_struct(input_dir, output_dir):
    """Mirror the directory structure of the input dataset."""
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    for label in os.listdir(input_dir):
        label_dir = os.path.join(input_dir, label)
        if os.path.isdir(label_dir):
            out_label_dir = os.path.join(output_dir, label)
            if not os.path.exists(out_label_dir):
                os.makedirs(out_label_dir)

def process_file(args):
    file_path, out_file_path = args
    
    # Skip if output file already exists
    if os.path.exists(out_file_path):
        return True
        
    try:
        if file_path.lower().endswith('.m4a'):
            ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
            command = [ffmpeg_exe, '-i', file_path, '-f', 'wav', '-v', 'quiet', '-']
            process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            stdout, _ = process.communicate()
            
            if process.returncode != 0:
                print(f"Error reading {file_path} via ffmpeg")
                return False
                
            wav_io = io.BytesIO(stdout)
            y, sr = librosa.load(wav_io, sr=TARGET_SR)
        else:
            y, sr = librosa.load(file_path, sr=TARGET_SR)
            
        # 1. Trim leading and trailing silence
        y_trimmed, _ = librosa.effects.trim(y, top_db=TOP_DB)
        
        # 2. Peak Normalization
        y_normalized = librosa.util.normalize(y_trimmed)
        
        # 3. Export as WAV cleanly
        sf.write(out_file_path, y_normalized, TARGET_SR, format='WAV', subtype='PCM_16')
        return True
        
    except Exception as e:
        print(f"Failed to process {file_path}: {e}")
        return False

def get_file_list(input_dir, output_dir):
    file_list = []
    for label in os.listdir(input_dir):
        label_dir = os.path.join(input_dir, label)
        if os.path.isdir(label_dir):
            for root, _, files in os.walk(label_dir):
                for filename in files:
                    if filename.lower().endswith(('.wav', '.mp3', '.m4a')):
                        file_path = os.path.join(root, filename)
                        # Always save output as .wav
                        base_name = os.path.splitext(filename)[0]
                        out_file_name = f"{base_name}.wav"
                        out_file_path = os.path.join(output_dir, label, out_file_name)
                        file_list.append((file_path, out_file_path))
    return file_list

def main():
    print(f"Starting dataset preprocessing -> Input: {INPUT_DIR}, Output: {OUTPUT_DIR}")
    
    if not os.path.exists(INPUT_DIR):
        print(f"Error: Input directory '{INPUT_DIR}' not found!")
        return
        
    create_dir_struct(INPUT_DIR, OUTPUT_DIR)
    file_list = get_file_list(INPUT_DIR, OUTPUT_DIR)
    
    print(f"Found {len(file_list)} audio files to process.")
    
    success_count = 0
    # Process files concurrently 
    with ThreadPoolExecutor(max_workers=min(32, os.cpu_count() + 4)) as executor:
        results = list(tqdm(executor.map(process_file, file_list), total=len(file_list)))
        success_count = sum(results)
            
    print(f"\nPreprocessing completed! Successfully processed {success_count}/{len(file_list)} files.")

if __name__ == "__main__":
    main()
