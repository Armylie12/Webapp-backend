import threading
import sqlite3
import uvicorn
import bcrypt
import math
import time
import torch
import torch.nn as nn
import joblib
import numpy as np
import pandas as pd
import socket
import json  # <--- เพิ่ม Library นี้เพื่อแก้ปัญหา JSON Error
from fastapi import FastAPI, HTTPException, Depends, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from contextlib import asynccontextmanager
from pythonosc.dispatcher import Dispatcher
from pythonosc.osc_server import BlockingOSCUDPServer
from pydantic import BaseModel
from datetime import datetime, timedelta
from jose import JWTError, jwt
from typing import List

# ==========================================
# ⚙️ CONFIGURATION
# ==========================================
OSC_IP = "0.0.0.0"   # IP สำหรับรับ OSC
OSC_PORT = 12345     # Port สำหรับรับ OSC

UDP_IP = "0.0.0.0"   # IP สำหรับรับ UDP
UDP_PORT = 4444      # Port สำหรับรับ UDP (GY-BMI160)

DB_NAME = "medical.db"
SECRET_KEY = "mysecretkey"
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 600
TIMEOUT_SECONDS = 3.0

# ==========================================
# 🧠 AI MODEL SETUP
# ==========================================
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class GRUModel(nn.Module):
    def __init__(self, input_size=24, hidden_size=128, num_classes=3, dropout=0.3229, dense_units=32):
        super(GRUModel, self).__init__()
        self.gru = nn.GRU(input_size, hidden_size, num_layers=2, batch_first=True, dropout=dropout, bidirectional=False)
        self.bn = nn.BatchNorm1d(hidden_size)
        self.dropout_fc = nn.Dropout(dropout)
        self.fc1 = nn.Linear(hidden_size, dense_units)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(dense_units, num_classes)

    def forward(self, x):
        out, _ = self.gru(x)
        out = out[:, -1, :] 
        out = self.bn(out)
        out = self.dropout_fc(out)
        out = self.fc1(out)
        out = self.relu(out)
        out = self.fc2(out)
        return out

model = GRUModel().to(device)
scaler = None
label_encoder = None

def load_ai_assets():
    global scaler, label_encoder
    try:
        model.load_state_dict(torch.load("best_model.pth", map_location=device))
        model.eval()
        scaler = joblib.load("scaler.pkl")
        label_encoder = joblib.load("label_encoder.pkl")
        print("✅ AI Brain Loaded: Model, Scaler, and Encoder are ready.")
    except Exception as e:
        print(f"⚠️ Warning: Could not load AI files. Prediction will not work. ({e})")

REQUIRED_FEATURES = [
    'ACC_X_Mean', 'ACC_X_P75', 'ACC_X_Median', 'ACC_X_SD',
    'ACC_Y_SD', 'ACC_Y_Kurt', 'ACC_Y_P95', 'ACC_Y_P90',
    'ACC_Z_P90', 'ACC_Z_SD', 'ACC_Z_P75', 'ACC_Z_P95',
    'GYRO_X_P95', 'GYRO_X_Mean', 'GYRO_X_SD', 'GYRO_X_Median',
    'GYRO_Y_SD', 'GYRO_Y_Mean', 'GYRO_Y_P95', 'GYRO_Y_P75',
    'GYRO_Z_SD', 'GYRO_Z_P90', 'GYRO_Z_P95', 'GYRO_Z_Mean'
]

def extract_features_from_1sec(data_list):
    df = pd.DataFrame(data_list)
    if df.empty: return [0.0] * 24
    feats = {}
    
    # ACC Features
    feats['ACC_X_Mean'] = df['acc_x'].mean(); feats['ACC_X_P75'] = df['acc_x'].quantile(0.75)
    feats['ACC_X_Median'] = df['acc_x'].median(); feats['ACC_X_SD'] = df['acc_x'].std()
    feats['ACC_Y_SD'] = df['acc_y'].std(); feats['ACC_Y_Kurt'] = df['acc_y'].kurt()
    feats['ACC_Y_P95'] = df['acc_y'].quantile(0.95); feats['ACC_Y_P90'] = df['acc_y'].quantile(0.90)
    feats['ACC_Z_P90'] = df['acc_z'].quantile(0.90); feats['ACC_Z_SD'] = df['acc_z'].std()
    feats['ACC_Z_P75'] = df['acc_z'].quantile(0.75); feats['ACC_Z_P95'] = df['acc_z'].quantile(0.95)

    # GYRO Features
    feats['GYRO_X_P95'] = df['gyro_x'].quantile(0.95); feats['GYRO_X_Mean'] = df['gyro_x'].mean()
    feats['GYRO_X_SD'] = df['gyro_x'].std(); feats['GYRO_X_Median'] = df['gyro_x'].median()
    feats['GYRO_Y_SD'] = df['gyro_y'].std(); feats['GYRO_Y_Mean'] = df['gyro_y'].mean()
    feats['GYRO_Y_P95'] = df['gyro_y'].quantile(0.95); feats['GYRO_Y_P75'] = df['gyro_y'].quantile(0.75)
    feats['GYRO_Z_SD'] = df['gyro_z'].std(); feats['GYRO_Z_P90'] = df['gyro_z'].quantile(0.90)
    feats['GYRO_Z_P95'] = df['gyro_z'].quantile(0.95); feats['GYRO_Z_Mean'] = df['gyro_z'].mean()
    
    return [feats.get(f, 0.0) for f in REQUIRED_FEATURES]

# ==========================================
# 🛠️ DATABASE & SECURITY
# ==========================================
def init_db():
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    cursor.execute('''CREATE TABLE IF NOT EXISTS patients (id TEXT PRIMARY KEY, name TEXT NOT NULL, age INTEGER, gender TEXT, weight REAL, height REAL, hn TEXT, treatment_history TEXT, risk_level TEXT, image TEXT, created_at TEXT)''')
    cursor.execute('''CREATE TABLE IF NOT EXISTS users (username TEXT PRIMARY KEY, password_hash TEXT NOT NULL, role TEXT DEFAULT 'admin', email TEXT, phone TEXT)''')
    conn.commit(); conn.close()

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="token")

def verify_password(plain, hashed): return bcrypt.checkpw(plain.encode('utf-8'), hashed.encode('utf-8'))
def create_access_token(data: dict):
    to_encode = data.copy()
    to_encode.update({"exp": datetime.utcnow() + timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)})
    return jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)

async def get_current_user(token: str = Depends(oauth2_scheme)):
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        if payload.get("sub") is None: raise HTTPException(401)
        return payload.get("sub")
    except JWTError: raise HTTPException(401)

class PatientModel(BaseModel):
    id: str; name: str; age: int; gender: str; weight: float = 0.0; height: float = 0.0
    hn: str; treatment_history: str = "-"; risk_level: str = "Low"; image: str = ""
class UserProfileUpdate(BaseModel): email: str; phone: str
class SensorDataInput(BaseModel): raw_windows: List[List[dict]]

# ==========================================
# 📡 SENSOR LOGIC (UDP & OSC Unified)
# ==========================================
current_data = {
    "acc_x": 0.0, "acc_y": 0.0, "acc_z": 0.0, "acc_svm": 0.0, "acc_jerk": 0.0,
    "gyro_x": 0.0, "gyro_y": 0.0, "gyro_z": 0.0, "gyro_svm": 0.0, 
    "status": "Waiting for Sensor..."
}
prev_acc_svm = 0.0
last_packet_time = 0.0 

def process_sensor_data(ax, ay, az, gx, gy, gz):
    """ฟังก์ชันกลางสำหรับประมวลผลข้อมูลจากทุกช่องทาง"""
    global prev_acc_svm, current_data, last_packet_time
    last_packet_time = time.time()
    
    # 🔧 1. Auto Calibration (m/s² -> g)
    temp_svm = math.sqrt(ax**2 + ay**2 + az**2)
    div_factor = 1.0
    if temp_svm > 4.0: div_factor = 9.80665
    
    x = ax / div_factor
    y = ay / div_factor
    z = az / div_factor

    # 🔧 2. Calculate Features
    svm = math.sqrt(x**2 + y**2 + z**2)
    jerk = abs(svm - prev_acc_svm)
    prev_acc_svm = svm
    gyro_svm = math.sqrt(gx**2 + gy**2 + gz**2)

    # 🔧 3. Update Global State
    current_data.update({
        "acc_x": x, "acc_y": y, "acc_z": z,
        "acc_svm": svm, "acc_jerk": jerk,
        "gyro_x": gx, "gyro_y": gy, "gyro_z": gz,
        "gyro_svm": gyro_svm,
        "status": "Connected"
    })

# --- UDP Server (Modified for JSON & CSV) ---
def start_udp_server():
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind((UDP_IP, UDP_PORT))
    print(f"🚀 UDP Server running on {UDP_IP}:{UDP_PORT}")
    
    while True:
        try:
            data, _ = sock.recvfrom(2048)
            message = data.decode('utf-8').strip()
            
            raw_ax, raw_ay, raw_az = 0.0, 0.0, 0.0
            raw_gx, raw_gy, raw_gz = 0.0, 0.0, 0.0
            
            # ✅ รองรับ JSON (แก้ปัญหา {"ms":...})
            if message.startswith('{'):
                try:
                    j = json.loads(message)
                    # ดึงค่าตาม Key มาตรฐาน (เผื่อหลายรูปแบบ)
                    raw_ax = float(j.get('ax') or j.get('accX') or j.get('AcX') or 0)
                    raw_ay = float(j.get('ay') or j.get('accY') or j.get('AcY') or 0)
                    raw_az = float(j.get('az') or j.get('accZ') or j.get('AcZ') or 0)
                    raw_gx = float(j.get('gx') or j.get('gyroX') or j.get('GyX') or 0)
                    raw_gy = float(j.get('gy') or j.get('gyroY') or j.get('GyY') or 0)
                    raw_gz = float(j.get('gz') or j.get('gyroZ') or j.get('GyZ') or 0)
                except json.JSONDecodeError:
                    continue # JSON ผิดรูปแบบ ข้ามไป
            
            # ✅ รองรับ CSV (ax,ay,az,gx,gy,gz)
            else:
                parts = message.split(',')
                if len(parts) >= 6:
                    raw_ax, raw_ay, raw_az = float(parts[0]), float(parts[1]), float(parts[2])
                    raw_gx, raw_gy, raw_gz = float(parts[3]), float(parts[4]), float(parts[5])
                else:
                    continue

            process_sensor_data(raw_ax, raw_ay, raw_az, raw_gx, raw_gy, raw_gz)

        except Exception as e:
            print(f"❌ UDP Error: {e}")

# --- OSC Server ---
def handle_osc_sensor(address, *args):
    if len(args) >= 3:
        val_x, val_y, val_z = args[0], args[1], args[2]
        
        # ดึงค่าเดิมมาใช้ถ้าข้อมูลมาไม่ครบแกน
        curr_ax = current_data["acc_x"]
        curr_ay = current_data["acc_y"]
        curr_az = current_data["acc_z"]
        curr_gx = current_data["gyro_x"]
        curr_gy = current_data["gyro_y"]
        curr_gz = current_data["gyro_z"]

        if "Acc" in address or "ACC" in address:
            process_sensor_data(val_x, val_y, val_z, curr_gx, curr_gy, curr_gz)
        else:
            process_sensor_data(curr_ax, curr_ay, curr_az, val_x, val_y, val_z)

def start_osc():
    dispatcher = Dispatcher()
    dispatcher.map("/EmotiBit/*/Accelerometer", handle_osc_sensor)
    dispatcher.map("/EmotiBit/*/Gyroscope", handle_osc_sensor)
    dispatcher.map("/EmotiBit/*/ACC", handle_osc_sensor)
    dispatcher.map("/EmotiBit/*/GYRO", handle_osc_sensor)
    try:
        server = BlockingOSCUDPServer((OSC_IP, OSC_PORT), dispatcher)
        print(f"🚀 OSC Server running on {OSC_IP}:{OSC_PORT}")
        server.serve_forever()
    except: print(f"❌ OSC Error: Port {OSC_PORT} is busy.")

# ==========================================
# ⚡ FASTAPI APP SETUP
# ==========================================
@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    load_ai_assets()
    
    # รัน Background Threads
    t_osc = threading.Thread(target=start_osc, daemon=True)
    t_osc.start()
    
    t_udp = threading.Thread(target=start_udp_server, daemon=True)
    t_udp.start()
    
    yield

app = FastAPI(lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

@app.post("/token")
async def login(form_data: OAuth2PasswordRequestForm = Depends()):
    conn = sqlite3.connect(DB_NAME); c = conn.cursor()
    c.execute("SELECT password_hash FROM users WHERE username = ?", (form_data.username,))
    res = c.fetchone()
    conn.close()
    if not res or not verify_password(form_data.password, res[0]): raise HTTPException(400)
    return {"access_token": create_access_token({"sub": form_data.username}), "token_type": "bearer"}

@app.get("/api/data")
def get_sensor_data(user: str = Depends(get_current_user)):
    if time.time() - last_packet_time > TIMEOUT_SECONDS:
        current_data["status"] = "Disconnected"
    return current_data

# --- Patient & Profile Endpoints ---
@app.get("/api/patients")
def get_patients(user: str = Depends(get_current_user)):
    conn = sqlite3.connect(DB_NAME); conn.row_factory = sqlite3.Row
    rows = conn.cursor().execute("SELECT * FROM patients ORDER BY created_at DESC").fetchall()
    conn.close(); return rows

@app.post("/api/patients")
def create_patient(p: PatientModel, user: str = Depends(get_current_user)):
    conn = sqlite3.connect(DB_NAME)
    try:
        conn.cursor().execute("INSERT INTO patients VALUES (?,?,?,?,?,?,?,?,?,?,?)", 
                             (p.id, p.name, p.age, p.gender, p.weight, p.height, p.hn, p.treatment_history, p.risk_level, p.image, datetime.now().isoformat()))
        conn.commit()
    except Exception: raise HTTPException(400)
    finally: conn.close()
    return {"msg": "created"}

@app.put("/api/patients/{pid}")
def update_patient(pid: str, p: PatientModel, user: str = Depends(get_current_user)):
    conn = sqlite3.connect(DB_NAME)
    conn.cursor().execute("UPDATE patients SET name=?, age=?, gender=?, weight=?, height=?, hn=?, treatment_history=?, image=? WHERE id=?",
                         (p.name, p.age, p.gender, p.weight, p.height, p.hn, p.treatment_history, p.image, pid))
    conn.commit(); conn.close()
    return {"msg": "updated"}

@app.delete("/api/patients/{pid}")
def delete_patient(pid: str, user: str = Depends(get_current_user)):
    conn = sqlite3.connect(DB_NAME); conn.cursor().execute("DELETE FROM patients WHERE id=?", (pid,))
    conn.commit(); conn.close()
    return {"msg": "deleted"}

@app.get("/api/admin/profile")
def get_profile(user: str = Depends(get_current_user)):
    conn = sqlite3.connect(DB_NAME); conn.row_factory = sqlite3.Row
    res = conn.cursor().execute("SELECT username, email, phone FROM users WHERE username=?", (user,)).fetchone()
    conn.close()
    return dict(res) if res else HTTPException(404)

@app.put("/api/admin/profile")
def update_profile(p: UserProfileUpdate, user: str = Depends(get_current_user)):
    conn = sqlite3.connect(DB_NAME)
    conn.cursor().execute("UPDATE users SET email=?, phone=? WHERE username=?", (p.email, p.phone, user))
    conn.commit(); conn.close()
    return {"msg": "ok"}

@app.post("/predict")
def predict_risk(payload: SensorDataInput):
    if scaler is None or label_encoder is None:
        return {"status": "error", "message": "AI model not loaded"}
    try:
        if len(payload.raw_windows) != 6:
            return {"status": "error", "message": "Need exactly 6 seconds of data"}

        sequence_features = []
        for sec_data in payload.raw_windows:
            feats = extract_features_from_1sec(sec_data)
            sequence_features.append(feats)
            
        seq_df = pd.DataFrame(sequence_features, columns=REQUIRED_FEATURES)
        seq_scaled = scaler.transform(seq_df)
        input_tensor = torch.FloatTensor(seq_scaled).unsqueeze(0).to(device)

        with torch.no_grad():
            output = model(input_tensor)
            probs = torch.nn.functional.softmax(output, dim=1)
            confidence, predicted = torch.max(probs, 1)

        pred_index = predicted.item() 
        try:
            result_label = label_encoder.inverse_transform([pred_index])[0]
        except:
            result_label = str(pred_index)

        return {
            "status": "success",
            "risk": str(pred_index),
            "label": str(result_label),
            "confidence": f"{confidence.item() * 100:.1f}",
            "raw_score": float(confidence.item())
        }
    except Exception as e:
        import traceback; traceback.print_exc()
        return {"status": "error", "message": str(e)}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)