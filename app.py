from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse
import numpy as np
import joblib, shutil, os, io, base64, time
import psycopg
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import librosa, librosa.display
import soundfile as sf

from utils import extract_features, load_audio

app = FastAPI(title="Motor Detection API")
print("🔥 APP RUNNING 🔥")

# ================= CONFIG =================
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

MODEL_PATH = 'knn_model.pkl'
LABEL_ENCODER_PATH = 'label_encoder.pkl'
SCALER_PATH = 'scaler.pkl'

# ================= KNOWLEDGE =================
KERUSAKAN_INFO = {
    "kampasganda": {
        "deskripsi": "Kampas ganda aus atau kotor, menyebabkan getaran saat akselerasi dan tarikan awal terasa tidak halus.",
        "solusi": "Bersihkan kampas ganda dari debu dan kotoran, atau ganti dengan yang baru jika sudah aus agar performa kembali normal."
    },
    "normal": {
        "deskripsi": "Kondisi mesin dalam keadaan normal tanpa adanya indikasi kerusakan komponen utama.",
        "solusi": "Lanjutkan perawatan rutin seperti penggantian oli, pengecekan CVT, dan servis berkala untuk menjaga performa mesin."
    },
    "pistonkit": {
        "deskripsi": "Piston kit mengalami keausan yang menyebabkan suara mesin menjadi kasar dan performa menurun.",
        "solusi": "Segera lakukan penggantian piston kit untuk mencegah kerusakan lebih lanjut pada mesin."
    },
    "pully": {
        "deskripsi": "Kerusakan pada pulley CVT yang menyebabkan suara berisik dan perpindahan tenaga tidak optimal.",
        "solusi": "Periksa kondisi pulley dan lakukan penggantian jika ditemukan keausan atau kerusakan."
    },
    "roller": {
        "deskripsi": "Roller CVT mengalami keausan sehingga akselerasi menjadi tidak stabil dan terasa berat.",
        "solusi": "Ganti roller dengan ukuran dan berat yang sesuai spesifikasi motor untuk mengembalikan performa."
    },
    "vanbelt": {
        "deskripsi": "V-belt sudah aus atau retak sehingga berpotensi putus saat digunakan.",
        "solusi": "Segera ganti V-belt untuk menghindari kerusakan mendadak dan menjaga keamanan berkendara."
    }
}

# ================= DATABASE =================
def get_db():
    return psycopg.connect(
        host="localhost",
        dbname="motor_prediction",
        user="postgres",
        password="maospati21"
    )

def save_to_db(prediction, confidence, filename):
    try:
        with get_db() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO predictions (prediction, confidence, audio_path) VALUES (%s,%s,%s)",
                    (prediction, confidence, filename)
                )
    except Exception as e:
        print("DB ERROR:", e)

# ================= LOAD MODEL =================
model, le, scaler = None, None, None

def load_model():
    global model, le, scaler
    try:
        model = joblib.load(MODEL_PATH)
        le = joblib.load(LABEL_ENCODER_PATH)
        scaler = joblib.load(SCALER_PATH)
        print("✅ Model loaded")
    except Exception as e:
        print("❌ Load error:", e)

load_model()

# ================= ROOT =================
@app.get("/")
def root():
    return {"message": "API Running 🚀"}

# ================= AUDIO =================
@app.get("/audio/{filename}")
def get_audio(filename: str):
    path = os.path.join(UPLOAD_FOLDER, filename)
    return FileResponse(path) if os.path.exists(path) else {"error": "Not found"}

# ================= PREDICT =================
@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    temp = f"temp_{file.filename}"
    clean = f"clean_{file.filename}"

    try:
        # save file
        with open(temp, "wb") as f:
            shutil.copyfileobj(file.file, f)

        # ================= PREPROCESS =================
        y, sr = load_audio(temp)
        y, _ = librosa.effects.trim(y, top_db=20)
        y = librosa.util.normalize(y)

        sf.write(clean, y, sr, subtype='PCM_16')

        # ================= FEATURE =================
        features = extract_features(clean)
        features = scaler.transform([features])

        probs = model.predict_proba(features)[0]
        pred_idx = model.predict(features)[0]
        confidence = float(np.max(probs))
        prediction = le.inverse_transform([pred_idx])[0]

        if confidence < 0.70:
            prediction = "Unknown"

        print("📊", prediction, confidence)

        key = prediction.lower()
        info = KERUSAKAN_INFO.get(key, {})
        deskripsi = info.get("deskripsi", "-")
        solusi = info.get("solusi", "-")

        # ================= SAVE =================
        filename = f"audio_{int(time.time())}.wav"
        shutil.copy(temp, os.path.join(UPLOAD_FOLDER, filename))
        save_to_db(prediction, confidence, filename)

        # ================= VISUAL =================
        def to_base64(fig):
            buf = io.BytesIO()
            fig.savefig(buf, format='png')
            plt.close(fig)
            return base64.b64encode(buf.getvalue()).decode()

        fig1 = plt.figure(figsize=(10,3))
        librosa.display.waveshow(y, sr=sr)
        wave = to_base64(fig1)

        fig2 = plt.figure(figsize=(10,4))
        S = librosa.power_to_db(librosa.feature.melspectrogram(y=y, sr=sr))
        librosa.display.specshow(S, sr=sr)
        mel = to_base64(fig2)

        return {
            "prediction": prediction,
            "confidence": confidence,
            "deskripsi": deskripsi,
            "solusi": solusi,
            "waveform_image": f"data:image/png;base64,{wave}",
            "mel_spectrogram_image": f"data:image/png;base64,{mel}"
        }

    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

    finally:
        for f in [temp, clean]:
            if os.path.exists(f):
                os.remove(f)

# ================= HISTORY =================
@app.get("/history")
def history():
    try:
        with get_db() as conn:
            with conn.cursor() as cur:
                cur.execute("""
                    SELECT id, prediction, confidence, audio_path, created_at
                    FROM predictions ORDER BY created_at DESC
                """)
                rows = cur.fetchall()

        return [{
            "id": r[0],
            "prediction": r[1],
            "confidence": r[2],
            "audio_path": r[3],
            "date": r[4].isoformat(),
            "deskripsi": KERUSAKAN_INFO.get(r[1].lower(), {}).get("deskripsi", ""),
            "solusi": KERUSAKAN_INFO.get(r[1].lower(), {}).get("solusi", "")
        } for r in rows]

    except Exception as e:
        return {"error": str(e)}

# ================= DELETE =================
@app.delete("/history/{id}")
def delete_history(id: int):
    try:
        with get_db() as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM predictions WHERE id=%s", (id,))
        return {"message": "Deleted"}
    except Exception as e:
        return {"error": str(e)}

# ================= RUN =================
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)