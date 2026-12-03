# Real-Time Vehicle Analytics Pipeline

End-to-end vehicle detection, tracking, color estimation, line-crossing counting, PostgreSQL persistence, FastAPI backend, and React dashboard.

## Architecture

`MediaMTX (RTSP) -> OpenCV + YOLO11n + ByteTrack -> HSV Color + LineCounter -> PostgreSQL -> FastAPI -> React (Vite)`

## Prerequisites

- Python 3.13+ (virtual environment in `.venv/`)
- Node.js & npm (for `frontend/`)
- PostgreSQL 18+
- MediaMTX (`mediamtx/mediamtx.exe`) & FFmpeg (for RTSP streaming)
- Pretrained `yolo11n.pt` model weights in project root

## 1. Database Setup

1. Create the `vehicle_analytics` database in PostgreSQL and apply `database/schema.sql`:
   ```sql
   CREATE DATABASE vehicle_analytics;
   \c vehicle_analytics
   \i database/schema.sql
   ```
2. Copy `.env.example` to `.env` and fill in your PostgreSQL credentials:
   ```powershell
   Copy-Item .env.example .env
   ```
3. Verify connectivity:
   ```powershell
   .\.venv\Scripts\python.exe computer_vision\db_writer.py --check
   ```

## 2. Install Dependencies

- **Python:**
  ```powershell
  .\.venv\Scripts\python.exe -m pip install -r computer_vision\requirements.txt
  .\.venv\Scripts\python.exe -m pip install fastapi uvicorn
  ```
- **Frontend:**
  ```powershell
  Set-Location frontend; npm install
  ```

## 3. Running the Pipeline

1. **Start MediaMTX** (Terminal 1):
   ```powershell
   Set-Location mediamtx; .\mediamtx.exe
   ```
2. **Start FastAPI Backend** (Terminal 2):
   ```powershell
   .\.venv\Scripts\python.exe -m uvicorn backend.api:app --host 127.0.0.1 --port 8000
   ```
3. **Start React Dashboard** (Terminal 3, opens at `http://127.0.0.1:5173`):
   ```powershell
   Set-Location frontend; npm run dev
   ```
4. **Publish Video over RTSP** (Terminal 4, single pass):
   ```powershell
   ffmpeg -re -i traffic.mp4 -c:v libx264 -preset veryfast -tune zerolatency -pix_fmt yuv420p -g 25 -f rtsp rtsp://127.0.0.1:8554/traffic
   ```
5. **Start Live Analytics** (Terminal 5):
   ```powershell
   .\.venv\Scripts\python.exe computer_vision\run_live_analytics.py --rtsp-url rtsp://127.0.0.1:8554/traffic --enable-db --no-display
   ```

### Offline Video Test

```powershell
.\.venv\Scripts\python.exe computer_vision\run_yolo_bytetrack_test.py --no-display
```

## 4. Running Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s computer_vision -p "test_*.py" -v
.\.venv\Scripts\python.exe -m unittest discover -s backend -p "test_*.py" -v
```
