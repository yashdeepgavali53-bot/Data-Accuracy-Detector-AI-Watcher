import json
import os
import tempfile
import urllib.request
import cv2
try:
    import easyocr
except ImportError:
    easyocr = None
import numpy as np


def audit_image(image_bytes: bytes, suffix: str):
    """Checks image resolution/blur and extracts text via OCR."""
    errors = []
    with tempfile.NamedTemporaryFile(delete=False, suffix=f".{suffix}") as tmp:
        tmp.write(image_bytes)
        img_path = tmp.name

    img = cv2.imread(img_path)
    if img is None:
        os.remove(img_path)
        return [], [
            {
                "Row": 1,
                "Location": "Image File",
                "Issue": "Corrupted or unreadable image",
                "Action Taken": "Flagged",
            }
        ]

    h, w, _ = img.shape
    if w < 300 or h < 300:
        errors.append(
            {
                "Row": 1,
                "Location": f"Resolution ({w}x{h})",
                "Issue": "Low resolution image (<300px)",
                "Action Taken": "Flagged for review",
            }
        )

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur_score = cv2.Laplacian(gray, cv2.CV_64F).var()
    if blur_score < 80:
        errors.append(
            {
                "Row": 1,
                "Location": "Visual Quality",
                "Issue": f"Blurry image (sharpness: {blur_score:.1f})",
                "Action Taken": "Flagged",
            }
        )

    if easyocr is None:
        extracted_lines = []
    else:
        reader = easyocr.Reader(["en"], gpu=False)
        extracted_lines = reader.readtext(img_path, detail=0)
    os.remove(img_path)
    return extracted_lines, errors


def audit_video_and_extract_audio(video_bytes: bytes, suffix: str):
    """Samples 1 FPS for black frames on big videos and extracts lightweight MP3."""
    errors = []
    with tempfile.NamedTemporaryFile(delete=False, suffix=f".{suffix}") as tmp:
        tmp.write(video_bytes)
        vid_path = tmp.name

    cap = cv2.VideoCapture(vid_path)
    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 24
    frame_idx, seconds_checked = 0, 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % fps == 0:
            seconds_checked += 1
            if np.mean(frame) < 5:
                errors.append(
                    {
                        "Row": seconds_checked,
                        "Location": f"Timestamp {seconds_checked}s",
                        "Issue": "Black / blank video frame detected",
                        "Action Taken": "Flagged",
                    }
                )
        frame_idx += 1
    cap.release()

    mp3_path = vid_path + ".mp3"
    try:
        from moviepy.video.io.VideoFileClip import VideoFileClip
    except ImportError:
        from moviepy.editor import VideoFileClip 
    clip = VideoFileClip(vid_path)    
    if clip.audio is not None:
        clip.audio.write_audiofile(mp3_path, logger=None)
    else:
        errors.append(
            {
                "Row": 1,
                "Location": "Audio Track",
                "Issue": "Video contains no audio stream",
                "Action Taken": "Flagged",
            }
        )
        mp3_path = None
    clip.close()
    os.remove(vid_path)
    return mp3_path, errors


def transcribe_audio_groq(audio_path: str, groq_api_key: str) -> list:
    """Transcribes MP3/WAV audio using Groq Whisper API and returns text lines."""
    if not groq_api_key.strip() or not audio_path:
        return []
    boundary = "----WebKitFormBoundary7MA4YWxkTrZu0gW"
    with open(audio_path, "rb") as f:
        file_data = f.read()

    body = (
        (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="file"; filename="{os.path.basename(audio_path)}"\r\n'
            f"Content-Type: audio/mpeg\r\n\r\n"
        ).encode("utf-8")
        + file_data
        + (
            f"\r\n--{boundary}\r\n"
            f'Content-Disposition: form-data; name="model"\r\n\r\n'
            f"whisper-large-v3-turbo\r\n"
            f"--{boundary}--\r\n"
        ).encode("utf-8")
    )

    req = urllib.request.Request(
        "https://" + "api.groq.com/openai/v1/audio/transcriptions",
        data=body,
        headers={
            "Authorization": f"Bearer {groq_api_key.strip()}",
            "Content-Type": f"multipart/form-data; boundary={boundary}",
        },
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        transcript = json.loads(resp.read().decode("utf-8")).get("text", "")
    return transcript.splitlines()