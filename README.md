# Real-Time Vehicle Analytics Pipeline

A real-time vehicle analytics system that receives an RTSP video stream,
detects and tracks vehicles, estimates vehicle colors, counts
line-crossing events, stores crossing events in PostgreSQL, and displays
live analytics through a React dashboard.

> **Current implementation:** YOLO11n + ByteTrack + OpenCV. NVIDIA
> DeepStream is not used in the current executable pipeline because the
> development laptop does not have an NVIDIA GPU/CUDA/DeepStream
> environment.

## Contents

-   [Features](#features)
-   [Architecture](#architecture)
-   [Technology stack](#technology-stack)
-   [Project structure](#project-structure)
-   [Prerequisites](#prerequisites)
-   [Initial setup](#initial-setup)
-   [Database setup and verification](#database-setup-and-verification)
-   [Run the complete project](#run-the-complete-project)
-   [Useful commands](#useful-commands)
-   [API endpoints](#api-endpoints)
-   [Tests and production build](#tests-and-production-build)
-   [Pipeline workflow](#pipeline-workflow)
-   [Configuration](#configuration)
-   [Troubleshooting](#troubleshooting)
-   [Limitations](#limitations)

------------------------------------------------------------------------

## Features

-   RTSP video ingestion using MediaMTX.
-   Vehicle detection using YOLO11n.
-   Multi-object tracking using ByteTrack.
-   Detection of cars, motorcycles, buses, and trucks.
-   HSV-based heuristic vehicle color estimation.
-   Configurable virtual line for IN/OUT crossing counts.
-   Track-based duplicate-crossing prevention.
-   PostgreSQL storage for vehicle crossing events.
-   FastAPI endpoints for health, summary, events, and video status.
-   Annotated live MJPEG video feed.
-   React dashboard with KPIs, event history, filters, and live video.
-   Dashboard counter reset without deleting historical database
    records.

## Architecture

``` text
Sample Video / Camera
        |
      FFmpeg
        |
     MediaMTX (RTSP)
        |
 YOLO11n Vehicle Detection
        |
 ByteTrack Object Tracking
        |
 HSV Color Estimation
        |
 Line-Crossing Detection (IN / OUT)
        |
        +----------> PostgreSQL
        |
 Annotated Live Frames
        |
 FastAPI Backend
        |
 React Dashboard + MJPEG Video
```

## Technology stack

  Component           Technology
  ------------------- ------------------------------
  Video streaming     MediaMTX, RTSP, FFmpeg
  Vehicle detection   YOLO11n (Ultralytics)
  Object tracking     ByteTrack
  Image processing    OpenCV
  Color estimation    HSV heuristic
  Runtime             Python
  Database            PostgreSQL
  Backend             FastAPI, Uvicorn
  Frontend            React, Vite, JavaScript, CSS
  Version control     Git, GitHub

## Project structure

``` text
Vehicle-Analytics-Pipeline/
├── backend/
│   ├── api.py
│   └── test_api.py
├── computer_vision/
│   ├── configs/
│   │   └── line_config.json
│   ├── db_writer.py
│   ├── line_counter.py
│   ├── live_frame_store.py
│   ├── run_live_analytics.py
│   ├── run_yolo_bytetrack_test.py
│   ├── vehicle_color.py
│   ├── yolo_tracker.py
│   ├── requirements.txt
│   └── test_*.py
├── database/
│   └── schema.sql
├── frontend/
│   ├── src/
│   ├── package.json
│   └── vite.config.js
├── mediamtx/
│   └── mediamtx.yml
├── .env.example
├── .gitignore
└── README.md
```

Local-only assets such as `.env`, `.venv`, `traffic.mp4`, `yolo11n.pt`,
MediaMTX executable binaries, generated output, and TLS private
keys/certificates are not committed. Obtain or provide these locally
before running the project.

------------------------------------------------------------------------

## Prerequisites

Instructions below are for **Windows 10/11 and PowerShell**.

Install the following:

1.  Python 3.10 or later (developed with Python 3.13.2).
2.  Node.js and npm (developed with Node.js 22.14.0 and npm 10.9.2).
3.  PostgreSQL (tested with PostgreSQL 18).
4.  FFmpeg, available from PowerShell as `ffmpeg`.
5.  MediaMTX Windows release.
6.  Git.

No NVIDIA GPU is required for this YOLO/OpenCV version. CPU inference is
supported but may run slower than the source video frame rate.

Check that tools are available:

``` powershell
python --version
node --version
npm --version
git --version
ffmpeg -version
```

## Initial setup

### 1. Clone the repository

``` powershell
cd C:\Project
git clone https://github.com/khairnarnikhil352/Vehicle-Analytics-Pipeline.git
cd C:\Project\Vehicle-Analytics-Pipeline
```

If the repository is already cloned, simply open PowerShell and run:

``` powershell
cd C:\Project\Vehicle-Analytics-Pipeline
```

### 2. Create and activate the Python virtual environment

``` powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

If PowerShell blocks activation, run this in the current PowerShell
session and activate again:

``` powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

You can also run the project using the virtual environment's Python
executable directly without activating it:

``` powershell
.\.venv\Scripts\python.exe --version
```

### 3. Install Python dependencies

From the project root:

``` powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r computer_vision\requirements.txt
.\.venv\Scripts\python.exe -m pip install fastapi "uvicorn[standard]" pytest
```

### 4. Install frontend dependencies

``` powershell
cd frontend
npm install
cd ..
```

Run `npm install` from the `frontend` directory, not the project root.

### 5. Install MediaMTX

Download the Windows release from:

https://github.com/bluenviron/mediamtx/releases

Extract `mediamtx.exe` into the project's `mediamtx` directory. Expected
paths:

``` text
mediamtx\mediamtx.exe
mediamtx\mediamtx.yml
```

The executable is not committed to Git.

### 6. Add the video and YOLO model

Place a test video in the project root with this filename:

``` text
traffic.mp4
```

Place the YOLO model file in the project root if it is not automatically
downloaded:

``` text
yolo11n.pt
```

These large local assets are excluded from Git. Use a video file you
have permission to use.

------------------------------------------------------------------------

## Database setup and verification

### 1. Start PostgreSQL

Check the PostgreSQL service:

``` powershell
Get-Service *postgres*
```

For the local PostgreSQL 18 service used during development:

``` powershell
Start-Service postgresql-x64-18
Get-Service postgresql-x64-18
```

If your PostgreSQL service has a different name, use the name shown by
`Get-Service *postgres*`.

### 2. Create the database

Open SQL Shell (`psql`) or run:

``` powershell
& "C:\Program Files\PostgreSQL\18\bin\psql.exe" -U postgres
```

At the `postgres=#` prompt, execute:

``` sql
CREATE DATABASE vehicle_analytics;
\c vehicle_analytics
\q
```

If the database already exists, do not create it again.

### 3. Apply the database schema

Run from the project root:

``` powershell
& "C:\Program Files\PostgreSQL\18\bin\psql.exe" -U postgres -d vehicle_analytics -f database\schema.sql
```

If `psql` is already on PATH, this shorter command can be used:

``` powershell
psql -U postgres -d vehicle_analytics -f database\schema.sql
```

### 4. Configure environment variables

Create the local environment file:

``` powershell
Copy-Item .env.example .env
notepad .env
```

Set the values for your own PostgreSQL installation:

``` env
POSTGRES_HOST=localhost
POSTGRES_PORT=5432
POSTGRES_DB=vehicle_analytics
POSTGRES_USER=postgres
POSTGRES_PASSWORD=your_local_postgres_password
```

Replace the password with your own local PostgreSQL password. Never
commit `.env` or publish real credentials.

### 5. Verify database connection and table

From the project root:

``` powershell
.\.venv\Scripts\python.exe computer_vision\db_writer.py --check
```

Check the table and latest events using `psql`:

``` powershell
& "C:\Program Files\PostgreSQL\18\bin\psql.exe" -U postgres -d vehicle_analytics
```

At the `vehicle_analytics=#` prompt:

``` sql
\dt
SELECT COUNT(*) FROM vehicle_events;
SELECT * FROM vehicle_events ORDER BY timestamp DESC LIMIT 10;
\q
```

------------------------------------------------------------------------

## Run the complete project

**Important:** Start each component in a separate PowerShell terminal.
Open five terminals and keep the first four running while using the
dashboard.

First, in every terminal that needs project-relative paths, go to the
project root:

``` powershell
cd C:\Project\Vehicle-Analytics-Pipeline
```

### Terminal 1 --- Start MediaMTX RTSP server

``` powershell
cd C:\Project\Vehicle-Analytics-Pipeline
.\mediamtx\mediamtx.exe .\mediamtx\mediamtx.yml
```

Keep this terminal open.

### Terminal 2 --- Publish the sample video to MediaMTX

``` powershell
cd C:\Project\Vehicle-Analytics-Pipeline
ffmpeg -re -i ".\traffic.mp4" -c:v libx264 -preset veryfast -tune zerolatency -pix_fmt yuv420p -g 25 -bf 0 -an -f rtsp -rtsp_transport tcp "rtsp://127.0.0.1:8554/traffic"
```

Wait until MediaMTX reports that the `traffic` stream is ready. Keep
FFmpeg running while analytics is consuming the stream.

### Terminal 3 --- Start vehicle analytics

Recommended headless command for dashboard use:

``` powershell
cd C:\Project\Vehicle-Analytics-Pipeline
.\.venv\Scripts\python.exe computer_vision\run_live_analytics.py --rtsp-url rtsp://127.0.0.1:8554/traffic --enable-db --no-display
```

Alternative command with an OpenCV display window:

``` powershell
cd C:\Project\Vehicle-Analytics-Pipeline
.\.venv\Scripts\python.exe computer_vision\run_live_analytics.py --rtsp-url rtsp://127.0.0.1:8554/traffic --enable-db
```

Wait for the analytics process to connect to RTSP and start processing
frames.

### Terminal 4 --- Start FastAPI backend

``` powershell
cd C:\Project\Vehicle-Analytics-Pipeline
.\.venv\Scripts\python.exe -m uvicorn backend.api:app --host 127.0.0.1 --port 8000
```

Backend:

``` text
http://127.0.0.1:8000
```

Interactive API documentation:

``` text
http://127.0.0.1:8000/docs
```

### Terminal 5 --- Start React dashboard

``` powershell
cd C:\Project\Vehicle-Analytics-Pipeline\frontend
npm run dev
```

Open the dashboard in your browser:

``` text
http://127.0.0.1:5173
```

Vite forwards `/api` requests to the FastAPI backend at
`http://127.0.0.1:8000`.

### Startup order summary

1.  PostgreSQL service
2.  MediaMTX
3.  FFmpeg video publisher
4.  YOLO vehicle analytics
5.  FastAPI backend
6.  React dashboard

------------------------------------------------------------------------

## Useful commands

Run these from the project root unless a different directory is shown.

### Show analytics command-line options

``` powershell
.\.venv\Scripts\python.exe computer_vision\run_live_analytics.py --help
```

### Check database connectivity

``` powershell
.\.venv\Scripts\python.exe computer_vision\db_writer.py --check
```

### Check backend health in PowerShell

``` powershell
Invoke-RestMethod http://127.0.0.1:8000/api/health
```

### Get analytics summary

``` powershell
Invoke-RestMethod http://127.0.0.1:8000/api/summary
```

### Get recent vehicle events

``` powershell
Invoke-RestMethod "http://127.0.0.1:8000/api/events?limit=50"
```

### Check live video status

``` powershell
Invoke-RestMethod http://127.0.0.1:8000/api/video/status
```

### Reset live dashboard counters

This resets the live dashboard counters. It does **not** delete
historical `vehicle_events` records from PostgreSQL.

``` powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/api/counters/reset
```

### Run an offline YOLO + ByteTrack test

Check the script's available arguments first:

``` powershell
.\.venv\Scripts\python.exe computer_vision\run_yolo_bytetrack_test.py --help
```

### Check Python package installation

``` powershell
.\.venv\Scripts\python.exe -m pip list
```

### Stop running components

Use `Ctrl+C` in each terminal running MediaMTX, FFmpeg, analytics,
FastAPI, or Vite. Close the terminals after the processes stop.

------------------------------------------------------------------------

## API endpoints

  Method   Endpoint                Purpose
  -------- ----------------------- -------------------------------------------
  GET      `/api/health`           API and database health
  GET      `/api/summary`          Vehicle count and analytics summary
  GET      `/api/events`           Vehicle crossing events; supports filters
  GET      `/api/video/status`     Live processed-video status
  GET      `/api/video/stream`     Annotated MJPEG video stream
  POST     `/api/counters/reset`   Reset live dashboard counters

Example URLs:

``` text
http://127.0.0.1:8000/api/health
http://127.0.0.1:8000/api/summary
http://127.0.0.1:8000/api/events?limit=50
http://127.0.0.1:8000/api/video/status
http://127.0.0.1:8000/docs
```

The events endpoint supports query filters such as `limit`, `direction`,
`color`, and `label`.

------------------------------------------------------------------------

## Tests and production build

Run all computer vision tests:

``` powershell
cd C:\Project\Vehicle-Analytics-Pipeline
.\.venv\Scripts\python.exe -m pytest computer_vision -q
```

Run backend tests:

``` powershell
.\.venv\Scripts\python.exe -m pytest backend -q
```

Run both test groups:

``` powershell
.\.venv\Scripts\python.exe -m pytest computer_vision backend -q
```

Build the React frontend:

``` powershell
cd C:\Project\Vehicle-Analytics-Pipeline\frontend
npm run build
```

Preview the production build locally:

``` powershell
npm run preview
```

------------------------------------------------------------------------

## Pipeline workflow

1.  FFmpeg publishes the sample video to the MediaMTX RTSP server.
2.  The Python application reads frames from the RTSP stream.
3.  YOLO11n detects supported vehicle classes: car, motorcycle, bus, and
    truck.
4.  ByteTrack associates detections across frames and assigns tracking
    IDs.
5.  OpenCV and HSV-based heuristics estimate vehicle color.
6.  The line counter detects tracked vehicles crossing the configured
    virtual line and assigns IN or OUT direction.
7.  Crossing events are written to PostgreSQL when database writing is
    enabled.
8.  Annotated frames are exposed through the FastAPI MJPEG endpoint.
9.  The React dashboard displays summary metrics, event records,
    filters, status, and processed live video.
10. The reset endpoint clears live counters without deleting historical
    PostgreSQL events.

## Configuration

### Line-crossing coordinates

File:

``` text
computer_vision\configs\line_config.json
```

Adjust the virtual line coordinates and IN/OUT mapping for the camera
view. Coordinates must match the input frame dimensions. Incorrect line
placement or direction configuration can affect counts.

### MediaMTX

Configuration file:

``` text
mediamtx\mediamtx.yml
```

Local RTSP URL used in the run commands:

``` text
rtsp://127.0.0.1:8554/traffic
```

### YOLO model and tracker

The live script supports options for model path, tracker, confidence,
IoU, image size, device, output, and database behavior. Display all
supported options with:

``` powershell
.\.venv\Scripts\python.exe computer_vision\run_live_analytics.py --help
```

The `yolo11n.pt` weights are not included in Git. Provide the model
locally or allow Ultralytics to download it when supported by the
environment.

------------------------------------------------------------------------

## Troubleshooting

### `npm` reports `ENOENT` for `package.json`

The frontend `package.json` is inside the `frontend` directory. Run:

``` powershell
cd C:\Project\Vehicle-Analytics-Pipeline\frontend
npm install
npm run dev
```

### Frontend shows `ECONNREFUSED 127.0.0.1:8000`

Start the FastAPI backend in another terminal:

``` powershell
cd C:\Project\Vehicle-Analytics-Pipeline
.\.venv\Scripts\python.exe -m uvicorn backend.api:app --host 127.0.0.1 --port 8000
```

### MediaMTX reports that no stream is available or RTSP returns 404

1.  Confirm MediaMTX is running.
2.  Confirm FFmpeg is publishing to the exact path `traffic`.
3.  Confirm the RTSP URL is `rtsp://127.0.0.1:8554/traffic`.
4.  Start the analytics reader only after the publisher connects.

### MediaMTX reports that the reader is too slow

CPU inference may be slower than the source video's frame rate. MediaMTX
can discard frames when the reader cannot keep up. You can lower the
FFmpeg publishing rate for testing or use the supported stale-frame
option if freshness is more important than processing every frame. Check
the current script options using `--help` before adding flags.

### PostgreSQL connection errors

-   Check the PostgreSQL service with `Get-Service *postgres*`.
-   Confirm the `vehicle_analytics` database exists.
-   Confirm `.env` has the correct host, port, database, username, and
    password.
-   Confirm `database\schema.sql` has been applied.
-   Run
    `.\.venv\Scripts\python.exe computer_vision\db_writer.py --check`.

### YOLO model file not found

Confirm `yolo11n.pt` exists in the project root or configure a valid
model path using the CLI option shown by `--help`.

### Vehicle counts appear incorrect

Check the virtual line position, frame dimensions, IN/OUT mapping,
camera angle, object tracking continuity, and detection confidence.
Compare the output against manually reviewed video frames.

------------------------------------------------------------------------

## Performance and limitations

-   **CPU performance:** On a CPU-only system, processing can be slower
    than the source frame rate.
-   **RTSP frame drops:** If the reader cannot keep up with the
    publisher, frames may be discarded. Published and processed frame
    counts can differ.
-   **Color estimation:** Color is estimated with HSV heuristics; it is
    not a separately trained color-classification model. Lighting,
    shadows, reflections, and video quality affect results.
-   **Counting accuracy:** Counts depend on detection quality, tracking
    continuity, line placement, camera angle, and frame rate. Validate
    against manually counted ground truth before treating counts as
    production-accurate.
-   **DeepStream:** NVIDIA DeepStream is not part of the current
    executable pipeline. The current implementation uses YOLO11n,
    ByteTrack, and OpenCV.
-   **Live camera:** The documented run commands use a local video file.
    A live camera requires a reachable RTSP source and matching
    configuration.

## Repository

GitHub: https://github.com/khairnarnikhil352/Vehicle-Analytics-Pipeline

## License

No license has been specified for this repository. Add a license file if
you want to grant others explicit permission to use, modify, or
distribute the project.
