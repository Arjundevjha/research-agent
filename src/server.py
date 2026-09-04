"""
FastAPI Backend Server for the Research Agent.

Manages running research tasks as subprocesses, stores job logs, and exposes API endpoints
to list jobs, fetch logs, cancel runs, and read generated markdown reports.
"""

import os
import re
import json
import asyncio
import logging
from datetime import datetime
from typing import Dict, List, Optional
from fastapi import FastAPI, BackgroundTasks, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, PlainTextResponse

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("research-server")

app = FastAPI(
    title="Research Agent API",
    description="Backend for starting, tracking, and reading research reports",
    version="1.0.0"
)

# Allow CORS for development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Constants
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")
LOGS_DIR = os.path.join(OUTPUTS_DIR, "logs")

# Ensure directories exist
os.makedirs(OUTPUTS_DIR, exist_ok=True)
os.makedirs(LOGS_DIR, exist_ok=True)

# In-memory store for active processes
# job_id -> process object
active_processes: Dict[str, asyncio.subprocess.Process] = {}

def slugify(text: str) -> str:
    """Turn a topic string into a safe filename slug (matches main.py)."""
    text = text.lower().strip()
    text = re.sub(r"[^\w\s-]", "", text)
    text = re.sub(r"[\s_]+", "_", text)
    text = re.sub(r"-+", "-", text)
    return text[:60]

def get_job_meta_path(job_id: str) -> str:
    return os.path.join(LOGS_DIR, f"{job_id}.json")

def get_job_log_path(job_id: str) -> str:
    return os.path.join(LOGS_DIR, f"{job_id}.log")

def read_job_meta(job_id: str) -> Optional[dict]:
    meta_path = get_job_meta_path(job_id)
    if not os.path.exists(meta_path):
        return None
    try:
        with open(meta_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        logger.error(f"Error reading metadata for {job_id}: {e}")
        return None

def write_job_meta(job_id: str, data: dict):
    meta_path = get_job_meta_path(job_id)
    try:
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
    except Exception as e:
        logger.error(f"Error writing metadata for {job_id}: {e}")

async def monitor_subprocess(job_id: str, topic: str, process: asyncio.subprocess.Process, log_file):
    """Monitors the subprocess, waits for it, and updates metadata."""
    logger.info(f"Subprocess started for job {job_id} (PID {process.pid})")
    
    # Store PID in metadata
    meta = read_job_meta(job_id)
    if meta:
        meta["pid"] = process.pid
        write_job_meta(job_id, meta)
        
    try:
        # Wait for the subprocess to complete
        return_code = await process.wait()
        meta = read_job_meta(job_id)
        if not meta:
            meta = {}
            
        meta["completed_at"] = datetime.now().isoformat()
        
        # Check if it was cancelled
        if meta.get("status") == "cancelled":
            logger.info(f"Job {job_id} was cancelled by user.")
            return

        if return_code == 0:
            meta["status"] = "completed"
            logger.info(f"Job {job_id} completed successfully.")
            
            # Find the report file
            # Reports are named outputs/{slug}_{timestamp}.md
            slug = slugify(topic)
            # Scan outputs for matching files
            matched_file = None
            newest_time = 0.0
            
            if os.path.exists(OUTPUTS_DIR):
                for filename in os.listdir(OUTPUTS_DIR):
                    if filename.startswith(slug) and filename.endswith(".md"):
                        filepath = os.path.join(OUTPUTS_DIR, filename)
                        mtime = os.path.getmtime(filepath)
                        if mtime > newest_time:
                            newest_time = mtime
                            matched_file = filename
            
            if matched_file:
                meta["report_path"] = matched_file
                logger.info(f"Found report {matched_file} for job {job_id}")
            else:
                meta["error_message"] = "Report file not found after successful run."
                meta["status"] = "failed"
        else:
            meta["status"] = "failed"
            meta["error_message"] = f"Subprocess exited with return code {return_code}"
            logger.error(f"Job {job_id} failed with return code {return_code}")
            
        write_job_meta(job_id, meta)
        
    except Exception as e:
        logger.error(f"Error monitoring job {job_id}: {e}")
        meta = read_job_meta(job_id)
        if meta:
            meta["status"] = "failed"
            meta["error_message"] = str(e)
            meta["completed_at"] = datetime.now().isoformat()
            write_job_meta(job_id, meta)
    finally:
        # Clean up
        active_processes.pop(job_id, None)
        log_file.close()

# API Endpoints

@app.get("/api/config")
def get_config():
    """Retrieve active configuration details for display in the UI."""
    provider = os.getenv("LLM_PROVIDER", "google").lower()
    google_model = os.getenv("GOOGLE_MODEL", "gemini/gemini-2.5-flash")
    openrouter_model = os.getenv("FREE_MODEL", "openrouter/google/gemma-4-31b-it:free")
    
    active_model = google_model if provider == "google" else openrouter_model
    has_api_key = False
    
    if provider == "google":
        has_api_key = bool(os.getenv("GEMINI_API_KEY"))
    else:
        has_api_key = bool(os.getenv("OPENROUTER_API_KEY"))
        
    return {
        "llm_provider": provider,
        "active_model": active_model,
        "has_api_key": has_api_key,
        "logs_directory": LOGS_DIR,
        "reports_directory": OUTPUTS_DIR,
    }

@app.post("/api/research")
async def start_research(payload: dict, background_tasks: BackgroundTasks):
    """Kick off a new research task."""
    topic = payload.get("topic", "").strip()
    if not topic:
        raise HTTPException(status_code=400, detail="Topic is required")
        
    # Generate job ID
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    job_id = f"job_{timestamp}"
    
    # Initialize job metadata
    meta = {
        "job_id": job_id,
        "topic": topic,
        "status": "running",
        "created_at": datetime.now().isoformat(),
        "completed_at": None,
        "pid": None,
        "report_path": None,
        "error_message": None
    }
    write_job_meta(job_id, meta)
    
    log_path = get_job_log_path(job_id)
    
    try:
        # Open log file
        log_file = open(log_path, "w", encoding="utf-8")
        
        # Determine python path
        # Try .venv/bin/python first, fallback to sys.executable or python
        python_exe = os.path.join(BASE_DIR, ".venv", "bin", "python")
        if not os.path.exists(python_exe):
            # Try windows virtualenv path
            python_exe_win = os.path.join(BASE_DIR, ".venv", "Scripts", "python.exe")
            if os.path.exists(python_exe_win):
                python_exe = python_exe_win
            else:
                python_exe = "python"
                
        logger.info(f"Running subprocess using python interpreter: {python_exe}")
        
        # Start subprocess
        # We run 'main.py' and pass the topic as CLI argument
        process = await asyncio.create_subprocess_exec(
            python_exe,
            os.path.join(BASE_DIR, "main.py"),
            topic,
            stdout=log_file,
            stderr=log_file,
            cwd=BASE_DIR
        )
        
        # Store in active processes
        active_processes[job_id] = process
        
        # Start background task to monitor the subprocess
        background_tasks.add_task(monitor_subprocess, job_id, topic, process, log_file)
        
        return {"job_id": job_id, "status": "running"}
        
    except Exception as e:
        logger.error(f"Failed to start research task: {e}")
        meta["status"] = "failed"
        meta["error_message"] = f"Failed to start process: {str(e)}"
        meta["completed_at"] = datetime.now().isoformat()
        write_job_meta(job_id, meta)
        raise HTTPException(status_code=500, detail=f"Failed to initiate job: {e}")

@app.get("/api/jobs")
def list_jobs():
    """List all research jobs from history (JSON files)."""
    jobs = []
    if os.path.exists(LOGS_DIR):
        for filename in os.listdir(LOGS_DIR):
            if filename.endswith(".json"):
                job_id = filename[:-5]
                meta = read_job_meta(job_id)
                if meta:
                    jobs.append(meta)
    # Sort by creation date descending
    jobs.sort(key=lambda x: x.get("created_at", ""), reverse=True)
    return jobs

@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    """Get status of a specific job."""
    meta = read_job_meta(job_id)
    if not meta:
        raise HTTPException(status_code=404, detail="Job not found")
    return meta

@app.get("/api/jobs/{job_id}/logs", response_class=PlainTextResponse)
def get_job_logs(job_id: str):
    """Retrieve raw logs of a specific job."""
    log_path = get_job_log_path(job_id)
    if not os.path.exists(log_path):
        return ""
    try:
        with open(log_path, "r", encoding="utf-8") as f:
            return f.read()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to read logs: {e}")

@app.post("/api/jobs/{job_id}/cancel")
async def cancel_job(job_id: str):
    """Cancel a running research job by terminating the subprocess."""
    meta = read_job_meta(job_id)
    if not meta:
        raise HTTPException(status_code=404, detail="Job not found")
        
    if meta.get("status") not in ["running", "pending"]:
        return {"message": f"Job is already in state: {meta.get('status')}"}
        
    process = active_processes.get(job_id)
    if process:
        try:
            logger.info(f"Terminating subprocess PID {process.pid} for job {job_id}")
            process.terminate()
            # Wait briefly for termination
            for _ in range(10):
                if process.returncode is not None:
                    break
                await asyncio.sleep(0.1)
                
            if process.returncode is None:
                logger.info(f"Killing subprocess PID {process.pid} for job {job_id}")
                process.kill()
        except Exception as e:
            logger.error(f"Error terminating process: {e}")
            
    # Update metadata
    meta["status"] = "cancelled"
    meta["completed_at"] = datetime.now().isoformat()
    meta["error_message"] = "Cancelled by user."
    write_job_meta(job_id, meta)
    
    # Remove from active map
    active_processes.pop(job_id, None)
    
    return {"message": "Job cancelled successfully."}

@app.get("/api/reports")
def list_reports():
    """List all generated markdown reports."""
    reports = []
    if os.path.exists(OUTPUTS_DIR):
        for filename in os.listdir(OUTPUTS_DIR):
            if filename.endswith(".md"):
                filepath = os.path.join(OUTPUTS_DIR, filename)
                stat = os.stat(filepath)
                
                # Try to extract the title from the first non-empty line
                title = filename
                try:
                    with open(filepath, "r", encoding="utf-8") as f:
                        for line in f:
                            line = line.strip()
                            if line.startswith("#"):
                                title = line.lstrip("#").strip()
                                break
                            elif line:
                                title = line
                                break
                except Exception:
                    pass
                    
                reports.append({
                    "filename": filename,
                    "title": title,
                    "size_bytes": stat.st_size,
                    "modified_at": datetime.fromtimestamp(stat.st_mtime).isoformat()
                })
    # Sort by modification time descending
    reports.sort(key=lambda x: x.get("modified_at", ""), reverse=True)
    return reports

@app.get("/api/reports/{filename}")
def get_report(filename: str):
    """Retrieve markdown content of a specific report."""
    # Secure filename extraction to prevent path traversal
    safe_filename = os.path.basename(filename)
    filepath = os.path.abspath(os.path.join(OUTPUTS_DIR, safe_filename))
    
    # Verify the path is strictly inside the outputs directory
    if not filepath.startswith(os.path.abspath(OUTPUTS_DIR)):
        raise HTTPException(status_code=400, detail="Invalid filename")
        
    if not os.path.exists(filepath):
        raise HTTPException(status_code=404, detail="Report not found")
        
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            content = f.read()
        return {"filename": filename, "content": content}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to read report: {e}")

@app.delete("/api/reports/{filename}")
def delete_report(filename: str):
    """Delete a generated report."""
    # Secure filename extraction to prevent path traversal
    safe_filename = os.path.basename(filename)
    filepath = os.path.abspath(os.path.join(OUTPUTS_DIR, safe_filename))
    
    # Verify the path is strictly inside the outputs directory
    if not filepath.startswith(os.path.abspath(OUTPUTS_DIR)):
        raise HTTPException(status_code=400, detail="Invalid filename")
        
    if not os.path.exists(filepath):
        raise HTTPException(status_code=404, detail="Report not found")
        
    try:
        os.remove(filepath)
        # Also clean up any metadata files pointing to this report
        # by searching through jobs logs
        if os.path.exists(LOGS_DIR):
            for log_filename in os.listdir(LOGS_DIR):
                if log_filename.endswith(".json"):
                    job_id = log_filename[:-5]
                    meta = read_job_meta(job_id)
                    if meta and meta.get("report_path") == filename:
                        meta["report_path"] = None
                        write_job_meta(job_id, meta)
                        
        return {"message": "Report deleted successfully"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to delete report: {e}")

# Serve frontend build if it exists
FRONTEND_DIST = os.path.join(BASE_DIR, "frontend", "dist")
if os.path.exists(FRONTEND_DIST):
    app.mount("/", StaticFiles(directory=FRONTEND_DIST, html=True), name="frontend")
    logger.info("Serving compiled frontend from frontend/dist")
else:
    logger.warning("frontend/dist not found. Frontend assets will not be served at /.")
    @app.get("/")
    def read_root():
        return {
            "message": "Research Agent API server is running.",
            "frontend_status": "Not built yet. Run 'npm run build' inside the 'frontend/' folder."
        }

if __name__ == "__main__":
    import uvicorn
    # Read port from env or default to 8000
    port = int(os.getenv("PORT", 8000))
    logger.info(f"Starting API server on http://localhost:{port}")
    uvicorn.run("server:app", host="0.0.0.0", port=port, reload=True)
