import os

# Keep numerical libraries and ONNX Runtime conservative on small instances.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import json
import logging
import tempfile
import threading
import uuid
from pathlib import Path
from typing import Any

import cv2
import httpx
import numpy as np
from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from rapidocr_onnxruntime import RapidOCR

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger("muchi-ocr")

app = FastAPI(
    title="MuChi Chinese Subtitle OCR",
    version="1.0.0",
    description="Low-memory, asynchronous Chinese subtitle extraction from video.",
)

# One process / one OCR model. Do not increase Uvicorn workers on small RAM plans.
cv2.setNumThreads(1)
OCR_ENGINE = None
OCR_LOCK = threading.Lock()
TASK_LOCK = threading.Lock()
TASKS: dict[str, dict[str, Any]] = {}

MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", str(2 * 1024 * 1024 * 1024)))
SAMPLE_FPS = 2.0
MAX_OCR_WIDTH = 1280


def get_ocr() -> RapidOCR:
    """Load the ONNX models once, only when the first job needs OCR."""
    global OCR_ENGINE
    if OCR_ENGINE is None:
        with OCR_LOCK:
            if OCR_ENGINE is None:
                OCR_ENGINE = RapidOCR()
    return OCR_ENGINE


def update_task(task_id: str, **changes: Any) -> None:
    with TASK_LOCK:
        if task_id in TASKS:
            TASKS[task_id].update(changes)


def preprocess_frame(frame: np.ndarray, strength: int) -> np.ndarray:
    """Apply modest luminance-only CLAHE; strength=0 leaves the frame unchanged."""
    height, width = frame.shape[:2]
    if width > MAX_OCR_WIDTH:
        new_height = max(1, int(height * MAX_OCR_WIDTH / width))
        frame = cv2.resize(frame, (MAX_OCR_WIDTH, new_height), interpolation=cv2.INTER_AREA)

    if strength <= 0:
        return frame

    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    lightness, channel_a, channel_b = cv2.split(lab)
    clip_limit = 1.0 + (float(strength) / 100.0) * 3.0
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
    enhanced = clahe.apply(lightness)
    merged = cv2.merge((enhanced, channel_a, channel_b))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def is_near_duplicate(previous: np.ndarray | None, current: np.ndarray) -> bool:
    """Return True when fewer than 5% of thumbnail pixels changed materially."""
    if previous is None:
        return False
    small = cv2.resize(current, (160, 90), interpolation=cv2.INTER_AREA)
    delta = cv2.absdiff(previous, small)
    changed_ratio = float(np.count_nonzero(delta > 18)) / float(delta.size)
    return changed_ratio < 0.05


def read_ocr_text(engine: RapidOCR, frame: np.ndarray) -> list[str]:
    result, _elapsed = engine(frame)
    if not result:
        return []

    texts: list[str] = []
    for item in result:
        try:
            text = str(item[1]).strip()
            score = float(item[2]) if len(item) > 2 else 1.0
        except (TypeError, ValueError, IndexError):
            continue
        # Ignore empty detections and very weak OCR candidates.
        if text and score >= 0.35:
            texts.append(text)
    return texts


def append_subtitle(subtitles: list[dict[str, Any]], text: str, timestamp_ms: int) -> None:
    """Extend a repeated consecutive caption instead of creating duplicate rows."""
    if subtitles:
        last = subtitles[-1]
        if last["text"] == text and timestamp_ms - last["end_ms"] <= 1500:
            last["end_ms"] = max(last["end_ms"], timestamp_ms + 500)
            return

    subtitles.append(
        {
            "index": len(subtitles) + 1,
            "start_ms": timestamp_ms,
            "end_ms": timestamp_ms + 500,
            "text": text,
        }
    )


def gemini_cleanup(
    subtitles: list[dict[str, Any]], api_key: str
) -> list[dict[str, Any]]:
    """Deduplicate and correct Chinese text in small batches; retain original timings."""
    if not subtitles:
        return subtitles

    endpoint = (
        "https://generativelanguage.googleapis.com/v1beta/"
        "models/gemini-2.5-flash:generateContent"
    )
    cleaned: list[dict[str, Any]] = []

    with httpx.Client(timeout=httpx.Timeout(90.0, connect=15.0)) as client:
        for offset in range(0, len(subtitles), 80):
            batch = subtitles[offset : offset + 80]
            compact = [
                {
                    "index": row["index"],
                    "start_ms": row["start_ms"],
                    "end_ms": row["end_ms"],
                    "text": row["text"],
                }
                for row in batch
            ]
            prompt = (
                "You are a Chinese subtitle proofreader. Correct obvious Chinese OCR "
                "character errors and merge only adjacent/repeated fragments that clearly "
                "belong to the same spoken subtitle. Do not translate, summarize, invent "
                "words, or change meaning. Preserve the original time range; when merging "
                "adjacent rows use the first start_ms and last end_ms. Return ONLY a JSON "
                "array. Each item must contain integer start_ms, integer end_ms, and "
                "string text. Input JSON:\n"
                + json.dumps(compact, ensure_ascii=False)
            )
            response = client.post(
                endpoint,
                params={"key": api_key},
                json={
                    "contents": [{"parts": [{"text": prompt}]}],
                    "generationConfig": {
                        "temperature": 0.1,
                        "responseMimeType": "application/json",
                    },
                },
            )
            response.raise_for_status()
            payload = response.json()
            answer = payload["candidates"][0]["content"]["parts"][0]["text"]
            parsed = json.loads(answer)

            if not isinstance(parsed, list):
                raise ValueError("Gemini response is not a JSON array")

            for item in parsed:
                text = str(item.get("text", "")).strip()
                if not text:
                    continue
                start_ms = int(item.get("start_ms", batch[0]["start_ms"]))
                end_ms = int(item.get("end_ms", start_ms + 500))
                cleaned.append(
                    {
                        "index": len(cleaned) + 1,
                        "start_ms": max(0, start_ms),
                        "end_ms": max(start_ms, end_ms),
                        "text": text,
                    }
                )

    return cleaned


def process_video(
    task_id: str,
    video_path: str,
    bg_filter_strength: int,
    use_gemini_filter: bool,
    gemini_api_key: str | None,
) -> None:
    """Background worker: decode sequentially, OCR at 2 FPS, and store results."""
    capture = None
    try:
        update_task(task_id, status="processing", progress=15)
        capture = cv2.VideoCapture(video_path)
        if not capture.isOpened():
            raise ValueError("Không thể mở video. Hãy kiểm tra định dạng video.")

        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        if not np.isfinite(fps) or fps <= 0:
            fps = 25.0
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        frame_step = max(1, int(round(fps / SAMPLE_FPS)))
        estimated_samples = max(1, frame_count // frame_step) if frame_count else 0

        engine = get_ocr()
        subtitles: list[dict[str, Any]] = []
        previous_thumbnail = None
        frame_index = 0
        sampled_count = 0

        while True:
            ok, frame = capture.read()
            if not ok:
                break

            if frame_index % frame_step == 0:
                timestamp_ms = int((frame_index / fps) * 1000)
                thumbnail = cv2.cvtColor(
                    cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA),
                    cv2.COLOR_BGR2GRAY,
                )
                sampled_count += 1

                if not is_near_duplicate(previous_thumbnail, thumbnail):
                    previous_thumbnail = thumbnail
                    prepared = preprocess_frame(frame, bg_filter_strength)
                    for recognized_text in read_ocr_text(engine, prepared):
                        append_subtitle(subtitles, recognized_text, timestamp_ms)

                if estimated_samples:
                    progress = 15 + int(75 * min(sampled_count, estimated_samples) / estimated_samples)
                    update_task(task_id, progress=min(90, max(15, progress)))

            frame_index += 1

        capture.release()
        capture = None

        # Re-number after OCR and before optional post-processing.
        for index, row in enumerate(subtitles, start=1):
            row["index"] = index

        update_task(task_id, progress=92, subtitles=subtitles)
        if use_gemini_filter and gemini_api_key and subtitles:
            update_task(task_id, status="cleaning", progress=95)
            try:
                subtitles = gemini_cleanup(subtitles, gemini_api_key)
            except Exception as exc:
                # OCR output remains usable if Gemini is unavailable or rate-limited.
                logger.warning("Gemini cleanup failed for task %s: %s", task_id, exc)
                update_task(task_id, warning="Gemini lọc không thành công; giữ kết quả OCR gốc.")

        for index, row in enumerate(subtitles, start=1):
            row["index"] = index

        update_task(
            task_id,
            status="completed",
            progress=100,
            subtitles=subtitles,
            processed_frames=frame_index,
            sampled_frames=sampled_count,
        )
    except Exception as exc:
        logger.exception("OCR task %s failed", task_id)
        update_task(task_id, status="failed", progress=100, error=str(exc))
    finally:
        if capture is not None:
            capture.release()
        try:
            Path(video_path).unlink(missing_ok=True)
        except OSError:
            pass


@app.get("/")
def health() -> dict[str, str]:
    return {"service": "MuChi Chinese Subtitle OCR", "status": "ok", "version": "1.0.0"}


@app.post("/extract-subtitle", status_code=202)
async def extract_subtitle(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    bg_filter_strength: int = Form(35, ge=0, le=100),
    use_gemini_filter: bool = Form(False),
    gemini_api_key: str | None = Form(None),
) -> dict[str, Any]:
    if use_gemini_filter and not (gemini_api_key and gemini_api_key.strip()):
        raise HTTPException(
            status_code=422,
            detail="gemini_api_key là bắt buộc khi use_gemini_filter=true.",
        )

    suffix = Path(file.filename or "video.mp4").suffix[:12] or ".mp4"
    temp_file = tempfile.NamedTemporaryFile(prefix="muchi_ocr_", suffix=suffix, delete=False)
    video_path = temp_file.name
    total_bytes = 0

    try:
        with temp_file:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > MAX_UPLOAD_BYTES:
                    raise HTTPException(status_code=413, detail="Video vượt quá giới hạn dung lượng.")
                temp_file.write(chunk)
    except Exception:
        Path(video_path).unlink(missing_ok=True)
        raise
    finally:
        await file.close()

    if total_bytes == 0:
        Path(video_path).unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="File video rỗng.")

    task_id = str(uuid.uuid4())
    with TASK_LOCK:
        TASKS[task_id] = {
            "task_id": task_id,
            "status": "queued",
            "progress": 15,
            "subtitles": [],
            "error": None,
            "warning": None,
        }

    background_tasks.add_task(
        process_video,
        task_id,
        video_path,
        bg_filter_strength,
        use_gemini_filter,
        gemini_api_key.strip() if gemini_api_key else None,
    )
    return {"task_id": task_id, "status": "queued", "progress": 15}


@app.get("/status/{task_id}")
def get_status(task_id: str) -> dict[str, Any]:
    with TASK_LOCK:
        task = TASKS.get(task_id)
        if task is None:
            raise HTTPException(status_code=404, detail="Không tìm thấy task_id.")
        # Return a snapshot so callers cannot mutate in-memory task state.
        return dict(task)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=int(os.getenv("PORT", "8000")),
        workers=1,
    )
