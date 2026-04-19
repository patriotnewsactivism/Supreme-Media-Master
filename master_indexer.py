import os
import re
import sys

# Lenovo-safe thread caps for cooler CPU behavior
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "2")

import shutil # New tool for moving files
import time
import warnings
import subprocess
from datetime import datetime

import chromadb
from optimum.intel.openvino import OVModelForSpeechSeq2Seq
from transformers import AutoProcessor, pipeline

try:
    import librosa
except Exception:
    librosa = None

try:
    import cv2
    from ultralytics import YOLO
except Exception:
    cv2 = None
    YOLO = None

warnings.filterwarnings("ignore")

print(">>> SUPREME MEDIA MASTER V6: SEQUENTIAL STEADY-STATE ACTIVE <<<")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
drop_zone = os.path.join(BASE_DIR, "Drop_Zone")
processed_dir = os.path.join(BASE_DIR, "Processed_Archive")
failed_dir = os.path.join(BASE_DIR, "Failed_Archive")
case_dir = os.path.join(BASE_DIR, "Case_Files")
editorial_dir = os.path.join(case_dir, "Editorial_Desk")
processor_status_file = os.path.join(case_dir, "processor_status.txt")
database_path = os.path.join(BASE_DIR, "media_database")

for folder in (processed_dir, failed_dir, case_dir, editorial_dir):
    os.makedirs(folder, exist_ok=True)

client = chromadb.PersistentClient(path=database_path)
collection = client.get_or_create_collection(name="video_transcripts")

# Lenovo recommended low-power mode
SERIAL_LOW_CPU_MODE = True
MODEL_COOLDOWN_SECONDS = 1.0
ENABLE_AUDIO_REVIEW = True
ENABLE_VISUAL_REVIEW = True
REVIEW_FRAME_EVERY_SECONDS = 5
YOLO_IMGSZ = 256
YOLO_CONFIDENCE = 0.60
LIVE_STREAM_CHUNK_SECONDS = 20
STREAM_LINKS_FILE = os.path.join(BASE_DIR, "stream_sources.txt")
MODEL_CACHE_DIR = os.path.join(BASE_DIR, "local_models", "whisper_base_en_ov")

model = None
processor = None
whisper_pipeline = None
yolo_model = None

def format_time(seconds):
    minutes = int(seconds // 60)
    secs = int(seconds % 60)
    return f"{minutes:02d}:{secs:02d}"


def safe_move(src_path, dest_folder):
    if not os.path.exists(src_path):
        return
    name = os.path.basename(src_path)
    target = os.path.join(dest_folder, name)
    if os.path.exists(target):
        base, ext = os.path.splitext(name)
        target = os.path.join(dest_folder, f"{base}_{int(os.path.getmtime(src_path))}{ext}")
    shutil.move(src_path, target)


def append_case_log(log_name, lines):
    log_path = os.path.join(case_dir, log_name)
    with open(log_path, "a", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def log_status(message, reset=False):
    mode = "w" if reset else "a"
    with open(processor_status_file, mode, encoding="utf-8") as handle:
        handle.write(message + "\n")
    print(message)


def make_safe_name(value, max_length=80):
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "_", value).strip("._")
    return cleaned[:max_length] or "source"


def is_stream_source(value):
    return isinstance(value, str) and value.lower().startswith(("rtsp://", "rtmp://", "http://", "https://"))


def resolve_stream_url(source):
    lower = source.lower()
    if "youtube.com" in lower or "youtu.be" in lower:
        result = subprocess.run(
            [sys.executable, "-m", "yt_dlp", "-g", source],
            capture_output=True,
            text=True,
            check=False,
        )
        direct_urls = [line.strip() for line in result.stdout.splitlines() if line.strip()]
        if direct_urls:
            return direct_urls[0]
    return source


def capture_stream_sample(stream_url, seconds=LIVE_STREAM_CHUNK_SECONDS):
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = os.path.join(BASE_DIR, f"live_capture_{make_safe_name(stream_url, 40)}_{stamp}.mp4")
    result = subprocess.run(
        [
            "ffmpeg", "-y", "-t", str(seconds), "-i", stream_url,
            "-vf", "fps=1,scale=480:-1",
            "-c:v", "libx264",
            "-preset", "ultrafast",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac",
            "-ar", "16000",
            "-ac", "1",
            output_path,
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    if result.returncode != 0 or not os.path.exists(output_path):
        raise RuntimeError("Unable to capture the live stream sample.")
    return output_path


def load_whisper_engine():
    model_id = "openai/whisper-base.en"

    if os.path.isdir(MODEL_CACHE_DIR) and os.listdir(MODEL_CACHE_DIR):
        print("Loading Whisper from local cache...")
        loaded_model = OVModelForSpeechSeq2Seq.from_pretrained(MODEL_CACHE_DIR, local_files_only=True)
        loaded_processor = AutoProcessor.from_pretrained(MODEL_CACHE_DIR, local_files_only=True)
    else:
        print("Preparing Whisper engine...")
        try:
            loaded_model = OVModelForSpeechSeq2Seq.from_pretrained(model_id, export=True, local_files_only=True)
            loaded_processor = AutoProcessor.from_pretrained(model_id, local_files_only=True)
        except Exception:
            print("Local Whisper cache not found. First-time setup may need internet once.")
            loaded_model = OVModelForSpeechSeq2Seq.from_pretrained(model_id, export=True)
            loaded_processor = AutoProcessor.from_pretrained(model_id)

        try:
            os.makedirs(os.path.dirname(MODEL_CACHE_DIR), exist_ok=True)
            loaded_model.save_pretrained(MODEL_CACHE_DIR)
            loaded_processor.save_pretrained(MODEL_CACHE_DIR)
        except Exception:
            pass

    return pipeline(
        "automatic-speech-recognition",
        model=loaded_model,
        tokenizer=loaded_processor.tokenizer,
        feature_extractor=loaded_processor.feature_extractor,
        chunk_length_s=30,
    )


def sanitize_audio(input_path, output_path="temp_clean.wav"):
    subprocess.run(
        ["ffmpeg", "-y", "-i", input_path, "-ar", "16000", "-ac", "1", output_path],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return output_path


def detect_loud_segments(audio_path, threshold_db=-22, min_duration=1.5):
    if librosa is None:
        return []

    temp_audio = None
    source_path = audio_path
    if not audio_path.lower().endswith((".wav", ".mp3", ".m4a")):
        temp_audio = os.path.join(BASE_DIR, "temp_review_audio.wav")
        source_path = sanitize_audio(audio_path, temp_audio)

    try:
        y, sr = librosa.load(source_path, sr=16000)
        rms = librosa.feature.rms(y=y)[0]
        db = librosa.amplitude_to_db(rms, ref=max(rms.max(), 1e-6))
        times = librosa.times_like(rms, sr=sr)

        segments = []
        start_time = None
        for idx, value in enumerate(db):
            if value > threshold_db and start_time is None:
                start_time = times[idx]
            elif value <= threshold_db and start_time is not None:
                end_time = times[idx]
                if end_time - start_time >= min_duration:
                    segments.append((start_time, end_time))
                start_time = None

        if start_time is not None and len(times) > 0:
            end_time = times[-1]
            if end_time - start_time >= min_duration:
                segments.append((start_time, end_time))

        return segments
    finally:
        if temp_audio and os.path.exists(temp_audio):
            os.remove(temp_audio)


def estimate_vehicle_color(image):
    if cv2 is None or image is None or image.size == 0:
        return "unknown"

    avg_b, avg_g, avg_r = image.mean(axis=(0, 1))
    if max(avg_r, avg_g, avg_b) < 60:
        return "black"
    if min(avg_r, avg_g, avg_b) > 185:
        return "white"
    if abs(avg_r - avg_g) < 20 and abs(avg_g - avg_b) < 20:
        return "gray"
    if avg_r > avg_g + 25 and avg_r > avg_b + 25:
        return "red"
    if avg_b > avg_r + 25 and avg_b > avg_g + 25:
        return "blue"
    if avg_g > avg_r + 25 and avg_g > avg_b + 25:
        return "green"
    if avg_r > 140 and avg_g > 110 and avg_b < 110:
        return "yellow"
    if avg_r > 120 and avg_g > 120 and avg_b > 120:
        return "silver"
    return "unknown"


def detect_vehicle_colors(video_path, model, sample_every_seconds=1):
    if cv2 is None or model is None:
        return []

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    sample_interval = max(int(fps * sample_every_seconds), 1)
    frame_count = 0
    detections = []

    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break

        frame_count += 1
        if frame_count % sample_interval != 0:
            continue

        timestamp = frame_count / fps
        results = model.predict(frame, verbose=False, imgsz=YOLO_IMGSZ, conf=YOLO_CONFIDENCE)
        for result in results:
            for box in result.boxes:
                cls = int(box.cls[0])
                conf = float(box.conf[0])
                label_names = model.names
                label = label_names.get(cls, str(cls)) if isinstance(label_names, dict) else label_names[cls]
                if conf < 0.45 or label not in ["car", "truck", "bus", "motorcycle"]:
                    continue

                x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                crop = frame[max(y1, 0):max(y2, 0), max(x1, 0):max(x2, 0)]
                color_name = estimate_vehicle_color(crop)
                detections.append(f"[{format_time(timestamp)}] {label} | color={color_name} | confidence={conf:.2f}")

    cap.release()
    return detections


def detect_review_flags(transcript_text):
    categories = {
        "misconduct-risk": [
            "badge number", "supervisor", "illegal", "unlawful", "excessive force",
            "stop resisting", "am i being detained", "rights violated", "you can record",
            "first amendment", "search", "warrant", "retaliation"
        ],
        "pressure-language": [
            "trust me", "believe me", "calm down", "just comply", "don't worry",
            "listen to me", "do as i say"
        ],
        "aggression-language": [
            "shut up", "idiot", "stupid", "moron", "asshole", "fuck", "damn",
            "bitch", "threat", "intimidate", "harass"
        ],
        "possible-admission-language": [
            "i did it", "my fault", "i admit", "i'm sorry", "i lied", "i hit"
        ],
        "protest-or-crowd": [
            "protest", "crowd", "chant", "demonstration", "march", "signs"
        ],
    }

    hits = []
    category_times = {key: [] for key in categories}
    category_counts = {key: 0 for key in categories}

    for raw_line in transcript_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        if "]" in line:
            stamp, text = line.split("]", 1)
            timestamp = stamp + "]"
            cleaned_text = text.strip()
        else:
            timestamp = "[00:00]"
            cleaned_text = line

        lower_text = cleaned_text.lower()
        seconds = 0
        try:
            time_text = timestamp.strip("[]").split("-")[0].strip()
            mins, secs = time_text.split(":")
            seconds = int(mins) * 60 + int(secs)
        except Exception:
            seconds = 0

        for category, terms in categories.items():
            matched = [term for term in terms if term in lower_text]
            if matched:
                hits.append(f"{timestamp} [{category}] {', '.join(matched)} | {cleaned_text}")
                category_times[category].append(seconds)
                category_counts[category] += len(matched)

    clusters = []
    for category, times in category_times.items():
        times.sort()
        for index, start in enumerate(times):
            window_hits = sum(1 for t in times[index:] if t <= start + 300)
            if window_hits >= 3:
                clusters.append(f"[{format_time(start)}] Cluster alert: {window_hits} {category} hits within 5 minutes")
                break

    return hits, clusters, category_counts


def extract_key_lines(transcript_text, max_lines=6):
    preferred_terms = [
        "supervisor", "badge", "rights", "search", "warrant", "detained",
        "record", "retaliation", "comply", "threat", "force", "protest"
    ]
    selected = []

    for raw_line in transcript_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        lower_line = line.lower()
        if any(term in lower_line for term in preferred_terms):
            selected.append(line)
        if len(selected) >= max_lines:
            break

    if not selected:
        selected = [line.strip() for line in transcript_text.splitlines() if line.strip()][:max_lines]

    return selected


def build_editorial_package(filename, source, transcript_text, review_hits, clusters, loud_segments, category_counts):
    key_lines = extract_key_lines(transcript_text)
    dominant_categories = [name.replace("-", " ") for name, count in sorted(category_counts.items(), key=lambda item: item[1], reverse=True) if count > 0][:3]
    dominant_label = ", ".join(dominant_categories) if dominant_categories else "accountability review"
    loud_count = len(loud_segments)

    headline = f"Accountability Desk: Review triggered around {filename}"
    dek = f"A lightweight editor review flagged {dominant_label} markers while indexing source material for accountability reporting."

    article = [
        headline,
        "=" * len(headline),
        "",
        dek,
        "",
        "NEWS ARTICLE",
        "This automated draft was produced from indexed transcript evidence and is intended as an editorial starting point for review.",
        f"Source reviewed: {source}",
        f"Primary signal clusters: {dominant_label}",
        f"Loud audio segments detected: {loud_count}",
        "",
        "What happened:",
        "The indexing pass surfaced language patterns commonly associated with public accountability concerns, including requests for identification, rights-based objections, or escalatory phrasing. The goal is not to declare guilt, but to spotlight moments that merit a human editor's follow-up.",
        "",
        "Why it matters:",
        "Accountability reporting works best when raw footage, transcript evidence, and timelines are preserved together. This package turns that evidence into a newsroom-ready lead so a reviewer can quickly separate verified observations from speculation.",
        "",
        "Notable transcript moments:",
    ]
    article.extend([f"- {line}" for line in key_lines] or ["- No standout quotes were extracted."])
    if review_hits:
        article.extend(["", "Flag review markers:"] + [f"- {entry}" for entry in review_hits[:8]])
    if clusters:
        article.extend(["", "Cluster alerts:"] + [f"- {entry}" for entry in clusters[:5]])
    article.extend([
        "",
        "Editorial note:",
        "Use this draft in a gonzo, anti-misconduct accountability voice only after human fact-checking names, context, and chronology.",
    ])

    newsletter = [
        f"NEWSLETTER BRIEF | {filename}",
        "",
        f"Lead: Indexing flagged potential {dominant_label} signals in newly processed media.",
        f"Why subscribers should care: the system preserved a searchable timeline and extracted the moments most likely to need public-interest scrutiny.",
        "",
        "Quick bullets:",
        f"- Source: {source}",
        f"- Review hits: {len(review_hits)}",
        f"- Cluster alerts: {len(clusters)}",
        f"- Loud audio bursts: {loud_count}",
        "",
        "Suggested CTA:",
        "- Review the full transcript, confirm identities, and compare with official accounts before publication.",
    ]

    podcast = [
        f"PODCAST SCRIPT | {filename}",
        "",
        "[OPEN]",
        "Tonight on the accountability desk, the machine caught another thread worth pulling. This is not the verdict; this is the trailhead.",
        "",
        "[SETUP]",
        f"We processed {filename} and the review stack lit up around {dominant_label}. That means the transcript includes phrases and exchanges that deserve a closer, human listen.",
        "",
        "[EVIDENCE BEATS]",
    ]
    podcast.extend([f"- Read clip: {line}" for line in key_lines] or ["- Read clip: no quote extracted."])
    podcast.extend([
        "",
        "[COMMENTARY]",
        "The accountability angle here is simple: preserve the facts, track the timeline, and keep pressure on the gap between official narrative and recorded behavior.",
        "",
        "[CLOSE]",
        "Next step is verification: identify the parties, review the complete footage, and turn the strongest confirmed points into the final episode rundown.",
    ])

    return {
        "article": "\n".join(article) + "\n",
        "newsletter": "\n".join(newsletter) + "\n",
        "podcast": "\n".join(podcast) + "\n",
    }


def save_editorial_package(filename, package):
    stem = os.path.splitext(make_safe_name(filename, 60))[0]
    article_path = os.path.join(editorial_dir, f"{stem}_article.txt")
    newsletter_path = os.path.join(editorial_dir, f"{stem}_newsletter.txt")
    podcast_path = os.path.join(editorial_dir, f"{stem}_podcast.txt")

    for target_path, text in [
        (article_path, package["article"]),
        (newsletter_path, package["newsletter"]),
        (podcast_path, package["podcast"]),
    ]:
        with open(target_path, "w", encoding="utf-8") as handle:
            handle.write(text)

    append_case_log(
        "editorial_newsroom_log.txt",
        [
            f"File: {filename}",
            f"  Article: {os.path.basename(article_path)}",
            f"  Newsletter: {os.path.basename(newsletter_path)}",
            f"  Podcast: {os.path.basename(podcast_path)}",
            "",
        ],
    )


valid_extensions = ('.mp4', '.mkv', '.avi', '.mov', '.mp3', '.wav', '.mts', '.m4a')


def build_source_entries():
    entries = []
    seen = set()

    for filename in os.listdir(drop_zone):
        if filename.lower().endswith(valid_extensions):
            source_path = os.path.join(drop_zone, filename)
            key = ("local", os.path.normcase(source_path))
            if key not in seen:
                entries.append({
                    "display_name": filename,
                    "source_path": source_path,
                    "is_local_file": True,
                })
                seen.add(key)

    queued_sources = [arg.strip() for arg in sys.argv[1:] if arg.strip()]
    if os.path.exists(STREAM_LINKS_FILE):
        with open(STREAM_LINKS_FILE, "r", encoding="utf-8") as handle:
            queued_sources.extend(line.strip() for line in handle if line.strip() and not line.strip().startswith("#"))

    for raw_source in queued_sources:
        if not is_stream_source(raw_source):
            continue
        key = ("stream", raw_source)
        if key not in seen:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            entries.append({
                "display_name": f"live_{make_safe_name(raw_source, 30)}_{stamp}.mp4",
                "source_path": raw_source,
                "is_local_file": False,
            })
            seen.add(key)

    return entries


source_entries = build_source_entries()

if len(source_entries) == 0:
    log_status("Drop Zone is clear and no live streams are queued!", reset=True)
    raise SystemExit(0)

log_status(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Starting batch for {len(source_entries)} source(s).", reset=True)
log_status("Loading Intel Engine...")
if SERIAL_LOW_CPU_MODE:
    log_status(f"Serial low-CPU mode active: one file/model path at a time with {MODEL_COOLDOWN_SECONDS:.1f}s cooldown.")
whisper_pipeline = load_whisper_engine()

if ENABLE_VISUAL_REVIEW and YOLO is not None:
    print(f"Visual detector online in Lenovo low-power mode ({REVIEW_FRAME_EVERY_SECONDS} sec sampling, imgsz={YOLO_IMGSZ}).")
    print(f"Cooling down between Ears and Eyes ({MODEL_COOLDOWN_SECONDS:.1f}s)...")
    time.sleep(MODEL_COOLDOWN_SECONDS)
    yolo_model = YOLO(os.path.join(BASE_DIR, "yolov8n.pt"))
else:
    print("Visual detector is off — YOLO not available or disabled.")
    yolo_model = None

for item in source_entries:
    filename = item["display_name"]
    original_source = item["source_path"]
    file_path = original_source
    audio_path = original_source
    cleanup_temp = None
    log_status(f"--- Processing: {filename} ---")

    if is_stream_source(original_source):
        try:
            log_status(f"Capturing live sample from: {original_source}")
            resolved_source = resolve_stream_url(original_source)
            cleanup_temp = capture_stream_sample(resolved_source)
            file_path = cleanup_temp
            audio_path = cleanup_temp
        except Exception as e:
            log_status(f"FAILED: {filename}. Error: {e}")
            continue

    try:
        log_status(f"  [1/3] Ears active — transcribing audio...")
        try:
            result = whisper_pipeline(file_path, return_timestamps=True)
        except Exception:
            log_status("Engaging Sanitizer...")
            temp_wav = sanitize_audio(file_path)
            result = whisper_pipeline(temp_wav, return_timestamps=True)
            if os.path.exists(temp_wav):
                os.remove(temp_wav)

        transcript_text = ""
        for chunk in result.get("chunks", []):
            start = chunk["timestamp"][0]
            start_str = f"{int(start // 60):02d}:{int(start % 60):02d}" if start is not None else "00:00"
            transcript_text += f"[{start_str}] {chunk['text'].strip()}\n"

        log_status(f"  [1/3] Transcription complete — {len(transcript_text.splitlines())} lines captured.")

        collection.upsert(
            documents=[transcript_text],
            metadatas=[{"filename": filename, "source": original_source}],
            ids=[filename]
        )

        review_hits, clusters, category_counts = detect_review_flags(transcript_text)
        flagged_reasons = []

        if review_hits or clusters:
            append_case_log(
                "behavioral_review_log.txt",
                [f"File: {filename}", f"  Source: {original_source}"]
                + [f"  {entry}" for entry in review_hits]
                + [f"  {entry}" for entry in clusters]
                + [""],
            )
            flagged_reasons.append("behavioral review markers")

        if ENABLE_AUDIO_REVIEW:
            log_status("  [1b] Audio loudness scan running...")
        loud_segments = detect_loud_segments(audio_path) if ENABLE_AUDIO_REVIEW else []
        if loud_segments:
            append_case_log(
                "loud_audio_log.txt",
                [f"File: {filename}", f"  Source: {original_source}"]
                + [f"  [{format_time(start)} - {format_time(end)}] loud audio detected" for start, end in loud_segments]
                + [""],
            )
            flagged_reasons.append("loud audio")
            log_status(f"  [1b] Loudness scan complete — {len(loud_segments)} loud segment(s) found.")
        elif ENABLE_AUDIO_REVIEW:
            log_status("  [1b] Loudness scan complete — no loud segments detected.")

        if (
            ENABLE_VISUAL_REVIEW
            and file_path.lower().endswith((".mp4", ".mkv", ".avi", ".mov"))
            and yolo_model is not None
        ):
            log_status(f"  [2/3] Eyes active — scanning video for vehicles...")
            # One-in-one-out: let Whisper fully finish before Eyes start
            if SERIAL_LOW_CPU_MODE:
                time.sleep(MODEL_COOLDOWN_SECONDS)
            detections = detect_vehicle_colors(file_path, yolo_model, REVIEW_FRAME_EVERY_SECONDS)
            if detections:
                append_case_log(
                    "visual_detections_log.txt",
                    [f"File: {filename}", f"  Source: {original_source}"] + [f"  {entry}" for entry in detections] + [""],
                )
                log_status(f"  [2/3] Visual scan complete — {len(detections)} vehicle detection(s) logged.")
            else:
                log_status(f"  [2/3] Visual scan complete — no vehicles detected.")
        else:
            log_status(f"  [2/3] Visual scan skipped (audio-only or detector offline).")

        log_status(f"  [3/3] Building editorial package (article, newsletter, podcast)...")

        editorial_package = build_editorial_package(
            filename,
            original_source,
            transcript_text,
            review_hits,
            clusters,
            loud_segments,
            category_counts,
        )
        save_editorial_package(filename, editorial_package)

        if flagged_reasons:
            append_case_log(
                "flagged_files_log.txt",
                [f"File: {filename}", f"  Source: {original_source}", f"  Reasons: {', '.join(flagged_reasons)}", ""],
            )
            log_status("REVIEW FLAG: potential issues logged to Case_Files.")

        log_status("EDITORIAL DESK: article, newsletter, and podcast draft generated.")

        if item["is_local_file"]:
            safe_move(original_source, processed_dir)
            log_status(f"SUCCESS: {filename} moved to Processed_Archive.")
        else:
            log_status(f"SUCCESS: live stream sample from {original_source} analyzed.")

    except Exception as e:
        if item["is_local_file"]:
            safe_move(original_source, failed_dir)
        log_status(f"FAILED: {filename}. Error: {e}")
    finally:
        if cleanup_temp and os.path.exists(cleanup_temp):
            os.remove(cleanup_temp)
        if SERIAL_LOW_CPU_MODE:
            time.sleep(MODEL_COOLDOWN_SECONDS)

log_status(">>> BATCH COMPLETE. SOURCES PROCESSED. <<<")

