from flask import (
    Flask,
    render_template,
    request,
    url_for,
    Response,
    stream_with_context,
    redirect,
    send_from_directory,
    jsonify,
)
import os
import cv2
import numpy as np
import sys
import time
from fluvio import Fluvio
import json
from werkzeug.utils import secure_filename
import mimetypes
import shutil
from ultralytics import YOLO
from queue import Queue
import threading

app = Flask(__name__)


UPLOAD_FOLDER = "uploads"
STATIC_FOLDER = "static"
PROCESSED_FRAMES_FOLDER = os.path.join(STATIC_FOLDER, "processed_frames")
PROCESSED_VIDEO_FOLDER = os.path.join(STATIC_FOLDER, "processed_videos")
PROCESSED_IMAGE_FOLDER = os.path.join(STATIC_FOLDER, "processed_images")
DEBUG_FRAMES_FOLDER = os.path.join(STATIC_FOLDER, "debug_frames")

for folder in [
    UPLOAD_FOLDER,
    PROCESSED_FRAMES_FOLDER,
    PROCESSED_VIDEO_FOLDER,
    PROCESSED_IMAGE_FOLDER,
    DEBUG_FRAMES_FOLDER,
]:
    if not os.path.exists(folder):
        os.makedirs(folder)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["PROCESSED_VIDEO_FOLDER"] = PROCESSED_VIDEO_FOLDER


MODEL_PATH = "yolov8s.pt"
yolo_model = None
try:
    print(f"Loading YOLO model from: {MODEL_PATH}...")
    yolo_model = YOLO(MODEL_PATH)

    _ = yolo_model.predict(np.zeros((640, 640, 3)), verbose=False)
    print("YOLO model loaded successfully.")
except Exception as e:
    print(f"FATAL ERROR: Could not load the YOLO model ({MODEL_PATH}): {e}")
    print(
        "Ensure 'ultralytics' is installed (`pip install ultralytics`) and the model file exists."
    )
    yolo_model = None


PERSON_CLASS_INDEX = 0
DETECTION_THRESHOLD = 0.02125


HIGH_DENSITY_THRESHOLD = 5
CRITICAL_DENSITY_THRESHOLD = 8
HIGH_DENSITY_CELL_COUNT_THRESHOLD = 3
CRITICAL_DENSITY_CELL_COUNT_THRESHOLD = 2
GRID_ROWS = 8
GRID_COLS = 8
STATUS_HIERARCHY = {
    "Normal": 0,
    "High Density Cell Detected": 1,
    "High Density Warning": 2,
    "Critical Density Cell Detected": 3,
    "CRITICAL RISK": 4,
    "Processing Started": -2,
    "Analysis Incomplete": -1,
    "Analysis Incomplete (No Content)": -1,
    "Analysis Incomplete (Invalid Content)": -1,
    "Analysis Incomplete (Tiny Frame)": -1,
    "Error: Model Not Loaded": -10,
    "Error: Could not open input video": -5,
    "Error: Failed to initialize VideoWriter": -5,
    "Error: Video writing failed": -5,
    "Error: Output video generation failed": -5,
    "Error: Image processing failed": -5,
    "Error: Unsupported file type": -5,
    "Error: Unexpected failure during video processing": -6,
    "Error: Invalid video dimensions": -5,
    "Error: Processing Error": -7,
    "Error: TF Resource Exhausted": -8,
}


FLUVIO_CROWD_TOPIC = "crowd-data"
fluvio_client = None
fluvio_producer = None


def connect_fluvio():
    global fluvio_client, fluvio_producer
    if fluvio_producer:
        return True
    print("Attempting to connect to Fluvio...")
    sys.stdout.flush()
    try:
        fluvio_client = Fluvio.connect()
        print("Fluvio client connected.")
        fluvio_producer = fluvio_client.topic_producer(FLUVIO_CROWD_TOPIC)
        print(f"Fluvio producer ready for topic '{FLUVIO_CROWD_TOPIC}'.")
        sys.stdout.flush()
        return True
    except Exception as e:
        print(f"!!! FLUVIO ERROR: {e}")
        fluvio_client = None
        fluvio_producer = None
        return False


def send_to_fluvio(key, data_dict):
    global fluvio_producer
    if not fluvio_producer:
        return
    try:
        key_bytes = str(key).encode("utf-8")
        data_json_str = json.dumps(data_dict)
        data_bytes = data_json_str.encode("utf-8")
        fluvio_producer.send(key_bytes, data_bytes)
    except Exception as e:
        print(f"!!! FLUVIO WARNING sending data (Key: {key}): {e}")


live_status_lock = threading.Lock()
live_status_data = {"status": "Initializing", "persons": 0}

status_update_queue = Queue()


def analyze_density_grid(density_grid):
    """Analyzes the grid to determine status and risky cells."""

    high_density_cells = 0
    critical_density_cells = 0
    risky_cell_coords = []
    overall_status = "Normal"
    total_people_in_grid = 0

    if not isinstance(density_grid, list) or len(density_grid) != GRID_ROWS:
        return "Analysis Incomplete (Invalid Grid)", risky_cell_coords, 0, 0, 0

    for r_idx, row in enumerate(density_grid):
        if not isinstance(row, list) or len(row) != GRID_COLS:
            continue
        for c_idx, count in enumerate(row):
            try:
                person_count = int(count)
                total_people_in_grid += person_count
                if person_count >= CRITICAL_DENSITY_THRESHOLD:
                    critical_density_cells += 1
                    risky_cell_coords.append((r_idx, c_idx))
                elif person_count >= HIGH_DENSITY_THRESHOLD:
                    high_density_cells += 1
                    risky_cell_coords.append((r_idx, c_idx))
            except (ValueError, TypeError):
                continue

    if critical_density_cells >= CRITICAL_DENSITY_CELL_COUNT_THRESHOLD:
        overall_status = "CRITICAL RISK"
    elif critical_density_cells > 0:
        overall_status = "Critical Density Cell Detected"
    elif high_density_cells >= HIGH_DENSITY_CELL_COUNT_THRESHOLD:
        overall_status = "High Density Warning"
    elif high_density_cells > 0:
        overall_status = "High Density Cell Detected"

    return (
        overall_status,
        risky_cell_coords,
        total_people_in_grid,
        high_density_cells,
        critical_density_cells,
    )


def get_higher_priority_status(status1, status2):
    """Compares two status strings and returns the one with higher priority."""

    p1 = STATUS_HIERARCHY.get(status1, -99)
    p2 = STATUS_HIERARCHY.get(status2, -99)
    return status1 if p1 >= p2 else status2


def draw_text_with_bg(
    img, text, origin, font, scale, fg_color, bg_color, thickness, padding, bg_alpha
):
    """Draws text with a semi-transparent background."""

    try:
        text_size, baseline = cv2.getTextSize(text, font, scale, thickness)
        text_w, text_h = text_size
        x, y = origin

        rect_y1 = y - text_h - padding - baseline // 2
        rect_y2 = y + padding - baseline // 2
        rect_x1 = x - padding
        rect_x2 = x + text_w + padding

        rect_y1 = max(0, rect_y1)
        rect_x1 = max(0, rect_x1)
        rect_y2 = min(img.shape[0], rect_y2)
        rect_x2 = min(img.shape[1], rect_x2)

        if rect_y2 > rect_y1 and rect_x2 > rect_x1:
            sub_img = img[rect_y1:rect_y2, rect_x1:rect_x2]
            if sub_img.shape[0] > 0 and sub_img.shape[1] > 0:
                bg_rect = np.zeros(sub_img.shape, dtype=np.uint8)
                bg_rect[:] = bg_color
                res = cv2.addWeighted(sub_img, 1.0 - bg_alpha, bg_rect, bg_alpha, 0)
                img[rect_y1:rect_y2, rect_x1:rect_x2] = res
            else:
                print(f"Warning: Invalid sub-image for text background at {origin}.")

        cv2.putText(
            img,
            text,
            (x, y - baseline // 2),
            font,
            scale,
            fg_color,
            thickness,
            cv2.LINE_AA,
        )
    except Exception as e:
        print(f"Error drawing text '{text}' at {origin}: {e}")


def process_media_content(
    content, content_width, content_height, frame_or_image_index, is_live_stream=False
):
    """
    Processes a single image or video frame using YOLO: detects people, calculates density,
    determines status, draws overlays/text, sends data to Fluvio, and updates live status.
    Returns the processed content, frame status, and person count.
    """
    global live_status_data

    if content is None:
        return None, "Analysis Incomplete (No Content)", 0

    if yolo_model is None:

        error_frame = np.zeros(
            (content_height or 480, content_width or 640, 3), dtype=np.uint8
        )
        draw_text_with_bg(
            error_frame,
            "MODEL NOT LOADED!",
            (50, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            (0, 0, 0),
            2,
            5,
            0.7,
        )
        print(
            f"!!! Skipping processing for index {frame_or_image_index}: YOLO model not loaded."
        )

        if is_live_stream:
            with live_status_lock:
                live_status_data["status"] = "Error: Model Not Loaded"
                live_status_data["persons"] = 0
            status_update_queue.put(True)
        return error_frame, "Error: Model Not Loaded", 0

    start_process_time = time.time()
    processed_content = content.copy()

    content_status = "Analysis Incomplete"
    confirmed_person_count_this_content = 0
    density_grid = [[0 for _ in range(GRID_COLS)] for _ in range(GRID_ROWS)]
    risky_coords = []
    high_cells = 0
    crit_cells = 0

    try:

        results = yolo_model.predict(
            source=content,
            verbose=False,
            conf=DETECTION_THRESHOLD,
            classes=[PERSON_CLASS_INDEX],
        )

        if results and results[0]:
            detected_boxes = results[0].boxes.xyxy.cpu().numpy()

            confirmed_person_count_this_content = len(detected_boxes)
        else:
            confirmed_person_count_this_content = 0
            detected_boxes = []

        cell_height = content_height // GRID_ROWS
        cell_width = content_width // GRID_COLS

        if cell_height <= 0 or cell_width <= 0:
            print(
                f"Warning: Content dimensions ({content_width}x{content_height}) too small for grid. Skipping density."
            )
            content_status = "Analysis Incomplete (Tiny Frame)"
        else:

            for box in detected_boxes:
                xmin, ymin, xmax, ymax = box

                center_x = int((xmin + xmax) / 2)
                center_y = int((ymin + ymax) / 2)

                center_x = max(0, min(center_x, content_width - 1))
                center_y = max(0, min(center_y, content_height - 1))

                row = min(max(0, center_y // cell_height), GRID_ROWS - 1)
                col = min(max(0, center_x // cell_width), GRID_COLS - 1)
                density_grid[row][col] += 1

            content_status, risky_coords, _, high_cells, crit_cells = (
                analyze_density_grid(density_grid)
            )

        if fluvio_producer:
            fluvio_payload = {
                "timestamp": int(time.time()),
                "frame": frame_or_image_index,
                "density_grid": density_grid,
                "frame_status": content_status,
                "confirmed_persons": confirmed_person_count_this_content,
                "high_density_cells": high_cells,
                "critical_density_cells": crit_cells,
            }
            send_to_fluvio(f"media-{frame_or_image_index}", fluvio_payload)

        if is_live_stream:
            with live_status_lock:
                live_status_data["status"] = content_status
                live_status_data["persons"] = confirmed_person_count_this_content
            status_update_queue.put(True)

        overlay_alpha = 0.4
        overlay_color_critical = (0, 0, 255)
        overlay_color_high = (0, 165, 255)

        if cell_height > 0 and cell_width > 0:
            overlay = processed_content.copy()
            for r, c in risky_coords:
                cell_y_start = r * cell_height
                cell_y_end = (r + 1) * cell_height
                cell_x_start = c * cell_width
                cell_x_end = (c + 1) * cell_width
                color = (
                    overlay_color_critical
                    if density_grid[r][c] >= CRITICAL_DENSITY_THRESHOLD
                    else overlay_color_high
                )
                cv2.rectangle(
                    overlay,
                    (cell_x_start, cell_y_start),
                    (cell_x_end, cell_y_end),
                    color,
                    -1,
                )
            cv2.addWeighted(
                overlay,
                overlay_alpha,
                processed_content,
                1 - overlay_alpha,
                0,
                processed_content,
            )

        frame_display_status = content_status
        status_color = (0, 128, 0)
        if "CRITICAL" in frame_display_status:
            status_color = (0, 0, 255)
        elif (
            "Warning" in frame_display_status
            or "High" in frame_display_status
            or "Detected" in frame_display_status
        ):
            status_color = (0, 165, 255)
        elif "Error" in frame_display_status or "Incomplete" in frame_display_status:
            status_color = (0, 0, 255)

        if "CRITICAL" in frame_display_status:
            chance_text, chance_color = "Stampede Chance: Critical", (0, 0, 255)
        elif (
            "Warning" in frame_display_status
            or "High" in frame_display_status
            or "Detected" in frame_display_status
        ):
            chance_text, chance_color = "Stampede Chance: High", (0, 165, 255)
        else:
            chance_text, chance_color = "Stampede Chance: Low", (0, 128, 0)

        status_text = f"Risk: {frame_display_status}"
        person_count_text = f"Persons: {confirmed_person_count_this_content}"

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        font_thickness = 1
        text_padding = 5
        bg_alpha = 0.6
        bg_color = (0, 0, 0)

        draw_text_with_bg(
            processed_content,
            status_text,
            (10, 20 + text_padding),
            font,
            font_scale,
            status_color,
            bg_color,
            font_thickness,
            text_padding,
            bg_alpha,
        )
        (text_w_p, _), _ = cv2.getTextSize(
            person_count_text, font, font_scale, font_thickness
        )
        draw_text_with_bg(
            processed_content,
            person_count_text,
            (content_width - text_w_p - 10 - text_padding * 2, 20 + text_padding),
            font,
            font_scale,
            (255, 255, 255),
            bg_color,
            font_thickness,
            text_padding,
            bg_alpha,
        )
        (text_w_c, text_h_c), baseline_c = cv2.getTextSize(
            chance_text, font, font_scale, font_thickness
        )
        draw_text_with_bg(
            processed_content,
            chance_text,
            (10, content_height - 10 - baseline_c),
            font,
            font_scale,
            chance_color,
            bg_color,
            font_thickness,
            text_padding,
            bg_alpha,
        )

    except Exception as e:
        print(
            f"!!! UNEXPECTED ERROR during process_media_content (YOLO) for index {frame_or_image_index}: {e}"
        )

        error_frame = (
            content.copy()
            if content is not None
            else np.zeros(
                (content_height or 480, content_width or 640, 3), dtype=np.uint8
            )
        )
        err_msg = f"Processing Error: {type(e).__name__}"
        draw_text_with_bg(
            error_frame,
            err_msg,
            (10, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            (0, 0, 0),
            2,
            5,
            0.7,
        )
        content_status = "Error: Processing Error"
        confirmed_person_count_this_content = 0

        if is_live_stream:
            with live_status_lock:
                live_status_data["status"] = content_status
                live_status_data["persons"] = 0
            status_update_queue.put(True)
        return error_frame, content_status, confirmed_person_count_this_content

    return processed_content, content_status, confirmed_person_count_this_content


@app.route("/", methods=["GET"])
def index_route():
    """Serves the main upload page (index.html)."""
    return render_template("index.html")


@app.route("/upload_media", methods=["POST"])
def upload_media_route():
    """Handles media uploads, processes with YOLO, and shows results."""

    print("\n--- Request received for /upload_media ---")

    connect_fluvio()

    if yolo_model is None:
        print("!!! ERROR: YOLO model not loaded. Cannot process media.")

        return render_template(
            "results.html", prediction_status="Error: Model Not Loaded"
        )

    start_time = time.time()

    if "media" not in request.files:
        return "No media file part", 400
    media_file = request.files["media"]
    if media_file.filename == "":
        return "No selected file", 400
    original_filename = secure_filename(media_file.filename)
    unique_filename_prefix = f"{int(time.time())}_{os.urandom(4).hex()}"
    unique_original_filename = f"{unique_filename_prefix}_{original_filename}"
    upload_path = os.path.join(app.config["UPLOAD_FOLDER"], unique_original_filename)
    try:
        media_file.save(upload_path)
        print(f"Media saved to: {upload_path}")
    except Exception as e:
        print(f"Error saving media file: {e}")
        return f"Error saving file: {e}", 500

    mimetype = mimetypes.guess_type(upload_path)[0]
    file_type = "unknown"
    if mimetype:
        if mimetype.startswith("video/"):
            file_type = "video"
        elif mimetype.startswith("image/"):
            file_type = "image"
    print(f"Detected file type: {file_type}")

    processed_media_url = None
    download_video_url = None
    overall_processing_status = "Processing Started"
    max_persons = 0
    output_media_type = file_type

    if file_type == "video":
        base_name = os.path.splitext(f"processed_{unique_original_filename}")[0]
        output_video_filename = f"{base_name}.mp4"
        output_video_path = os.path.join(PROCESSED_VIDEO_FOLDER, output_video_filename)
        cap = None
        out_video = None

        try:
            cap = cv2.VideoCapture(upload_path)
            if not cap.isOpened():
                raise IOError(f"Failed to open input video file: {upload_path}")

            fps = cap.get(cv2.CAP_PROP_FPS)
            fps = fps if fps and fps > 0 else 30.0
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

            if width <= 0 or height <= 0:
                raise ValueError(f"Invalid video dimensions ({width}x{height})")

            print(f"Video Input: {width}x{height} @ {fps:.2f} FPS")

            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            try:
                test_output_path = os.path.join(
                    app.config["PROCESSED_VIDEO_FOLDER"],
                    f"codec_test_{unique_filename_prefix}.mp4",
                )
                test_writer = cv2.VideoWriter()
                if test_writer.open(
                    test_output_path,
                    cv2.VideoWriter_fourcc(*"avc1"),
                    fps,
                    (width, height),
                    True,
                ):
                    fourcc = cv2.VideoWriter_fourcc(*"avc1")
                    print("Using avc1 (H.264) codec.")
                else:
                    print("avc1 codec not available, using mp4v.")
                test_writer.release()
                if os.path.exists(test_output_path):
                    os.remove(test_output_path)
            except Exception as codec_e:
                print(f"Codec test failed ('avc1'): {codec_e}. Using mp4v.")
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")

            out_video = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))
            if not out_video.isOpened():
                raise IOError(
                    f"Failed to initialize VideoWriter for {output_video_path}"
                )

            print("VideoWriter opened. Processing frames...")
            frame_num = 0
            video_highest_status = "Normal"
            critical_frame_content_to_save = None
            first_processed_frame_content = None

            ret_first, first_frame = cap.read()
            if ret_first and first_frame is not None:

                first_processed_frame_content, first_frame_status, first_persons = (
                    process_media_content(
                        first_frame, width, height, -1, is_live_stream=False
                    )
                )
                if first_processed_frame_content is not None:
                    video_highest_status = first_frame_status
                    critical_frame_content_to_save = (
                        first_processed_frame_content.copy()
                    )
                    max_persons = first_persons
                print(f"Processed initial frame (Status: {first_frame_status})")
            else:
                print("Warning: Could not read the first frame.")

            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            frame_num = 0

            while True:
                ret, frame = cap.read()
                if not ret or frame is None:
                    break

                processed_frame, current_frame_status, people_count = (
                    process_media_content(
                        frame, width, height, frame_num, is_live_stream=False
                    )
                )

                if processed_frame is None:
                    print(
                        f"Warning: Skipping frame {frame_num} due to processing failure."
                    )
                    frame_num += 1
                    continue

                new_highest_status = get_higher_priority_status(
                    video_highest_status, current_frame_status
                )
                if STATUS_HIERARCHY.get(new_highest_status, -99) > STATUS_HIERARCHY.get(
                    video_highest_status, -99
                ):
                    video_highest_status = new_highest_status
                    critical_frame_content_to_save = processed_frame.copy()
                    print(
                        f"New highest status '{video_highest_status}' at frame {frame_num}."
                    )

                max_persons = max(max_persons, people_count)

                try:
                    out_video.write(processed_frame)
                except Exception as write_e:
                    print(f"!!! ERROR writing frame {frame_num}: {write_e}")
                    overall_processing_status = get_higher_priority_status(
                        overall_processing_status,
                        f"Error: Video writing failed frame {frame_num}",
                    )
                    break

                frame_num += 1

            print(f"Finished processing {frame_num} frames.")
            overall_processing_status = video_highest_status

        except Exception as video_proc_e:
            print(f"!!! ERROR during video processing: {video_proc_e}")
            overall_processing_status = get_higher_priority_status(
                overall_processing_status,
                f"Error: Video processing failed - {type(video_proc_e).__name__}",
            )
            processed_media_url = None
            download_video_url = None

            if out_video and out_video.isOpened():
                out_video.release()

            if os.path.exists(output_video_path):
                try:
                    os.remove(output_video_path)
                except OSError:
                    pass

        finally:
            if cap and cap.isOpened():
                cap.release()
                print("VideoCapture released.")
            if out_video and out_video.isOpened():
                out_video.release()
                print("VideoWriter released.")

        if overall_processing_status.startswith("Error:") is False:
            frame_to_save_display = (
                critical_frame_content_to_save
                if critical_frame_content_to_save is not None
                else first_processed_frame_content
            )
            if frame_to_save_display is not None:
                critical_frame_filename = f"display_{base_name}.jpg"
                critical_frame_path = os.path.join(
                    PROCESSED_FRAMES_FOLDER, critical_frame_filename
                )
                try:
                    cv2.imwrite(critical_frame_path, frame_to_save_display)
                    processed_media_url = url_for(
                        "static", filename=f"processed_frames/{critical_frame_filename}"
                    )
                    print(f"Saved display frame to {critical_frame_path}")
                except Exception as img_save_e:
                    print(f"!!! ERROR saving display frame image: {img_save_e}")
            else:
                print("!!! WARNING: No frame content to save as display image.")

        if (
            os.path.exists(output_video_path)
            and os.path.getsize(output_video_path) > 1024
        ):
            download_video_url = url_for(
                "static", filename=f"processed_videos/{output_video_filename}"
            )
            print(f"Full processed video available: {output_video_path}")
        else:

            if not overall_processing_status.startswith("Error:"):
                print(
                    f"!!! WARNING: Output video file missing or empty: {output_video_path}"
                )
                overall_processing_status = get_higher_priority_status(
                    overall_processing_status, "Error: Output video generation failed"
                )
            download_video_url = None
            if os.path.exists(output_video_path):
                try:
                    os.remove(output_video_path)
                except OSError:
                    pass

    elif file_type == "image":

        original_ext = os.path.splitext(original_filename)[1].lower()
        if original_ext not in [".jpg", ".jpeg", ".png", ".bmp", ".tiff"]:
            original_ext = ".jpg"
        base_name = os.path.splitext(f"processed_{unique_original_filename}")[0]
        output_image_filename = f"{base_name}{original_ext}"
        output_image_path = os.path.join(PROCESSED_IMAGE_FOLDER, output_image_filename)

        try:
            image = cv2.imread(upload_path)
            if image is None:
                raise ValueError("Could not read image file.")
            height, width = image.shape[:2]
            print(f"Image Input: {width}x{height}")

            processed_image, image_status, people_count = process_media_content(
                image, width, height, 0, is_live_stream=False
            )

            if processed_image is None:
                raise ValueError("Processing returned None.")

            overall_processing_status = image_status
            max_persons = people_count

            save_success = cv2.imwrite(output_image_path, processed_image)
            if not save_success:
                raise ValueError("Failed to save processed image.")

            print(f"Processed image saved to: {output_image_path}")
            processed_media_url = url_for(
                "static", filename=f"processed_images/{output_image_filename}"
            )
            download_video_url = None

        except Exception as img_proc_e:
            print(f"!!! ERROR during image processing: {img_proc_e}")
            overall_processing_status = get_higher_priority_status(
                overall_processing_status,
                f"Error: Image processing failed - {type(img_proc_e).__name__}",
            )
            processed_media_url = None
            download_video_url = None

    else:
        print(f"Unsupported file type: {mimetype or 'Unknown'}")
        overall_processing_status = "Error: Unsupported file type"
        processed_media_url = None
        download_video_url = None

    try:
        if os.path.exists(upload_path):
            os.remove(upload_path)
            print(f"Removed temporary upload: {upload_path}")
    except OSError as e:
        print(f"Warning: Could not remove temporary upload {upload_path}: {e}")

    processing_time_secs = time.time() - start_time
    print(f"Total upload processing time: {processing_time_secs:.2f} seconds")

    print(f"---> Rendering results page:")
    print(f"     Media Type: {output_media_type}")
    print(f"     Displayed Media URL: {processed_media_url}")
    print(f"     Download Video URL: {download_video_url}")
    print(f"     Overall Status: {overall_processing_status}")
    print(f"     Max Persons Detected: {max_persons}")

    return render_template(
        "results.html",
        output_media_type=output_media_type,
        processed_media_url=processed_media_url,
        download_video_url=download_video_url,
        prediction_status=overall_processing_status,
        max_persons=max_persons,
        processing_time=f"{processing_time_secs:.2f}",
    )


def generate_live_frames(camera_index=0):
    """Generator for processing and yielding live video frames using YOLO."""
    print(
        f"\n--- Request received for /video_feed (Live Stream) with camera index: {camera_index} ---"
    )
    connect_fluvio()

    live_cap = None

    def yield_error_frame(message="Error", width=640, height=480):
        blank_img = np.zeros((height, width, 3), dtype=np.uint8)
        font_scale = min(width, height) / 600.0
        (tw, th), _ = cv2.getTextSize(message, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
        text_x = max(10, int(width / 2 - tw / 2))
        text_y = int(height / 2 + th / 2)
        draw_text_with_bg(
            blank_img,
            message,
            (text_x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (0, 0, 255),
            (0, 0, 0),
            2,
            5,
            0.7,
        )
        ret_enc, buffer = cv2.imencode(".jpg", blank_img)
        if ret_enc:
            frame_bytes = buffer.tobytes()
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
            )

    if yolo_model is None:
        print("!!! ERROR: YOLO model not loaded. Cannot start live stream.")

        with live_status_lock:
            live_status_data["status"] = "Error: Model Not Loaded"
            live_status_data["persons"] = 0
        status_update_queue.put(True)
        yield from yield_error_frame("ML Model Load Failed")
        return

    try:
        print(f"Attempting to open camera index: {camera_index}")
        live_cap = cv2.VideoCapture(camera_index)
        source_desc = f"webcam ({camera_index})"
        if not live_cap.isOpened():

            print(f"Warning: Cannot open {source_desc}. Trying fallback video...")
            fallback_video_path = "videoplayback.mp4"
            if os.path.exists(fallback_video_path):
                live_cap = cv2.VideoCapture(fallback_video_path)
                source_desc = f"fallback video ({fallback_video_path})"
                if live_cap.isOpened():
                    print(f"Using {source_desc}")
                else:
                    raise IOError(
                        f"Failed to open primary camera ({camera_index}) AND fallback video."
                    )
            else:
                raise IOError(
                    f"Failed to open camera index {camera_index} and fallback video not found."
                )

        frame_width = int(live_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(live_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if frame_width <= 0 or frame_height <= 0:

            if live_cap.isOpened():
                live_cap.release()
            raise ValueError(
                f"Invalid dimensions from {source_desc} (Index: {camera_index})"
            )

        print(f"Live stream started ({source_desc}): {frame_width}x{frame_height}")

        frame_num = 0
        while True:
            ret, frame = live_cap.read()
            if not ret or frame is None:

                is_file_source = live_cap.get(cv2.CAP_PROP_POS_AVI_RATIO)
                is_camera_source = not is_file_source or is_file_source == -1

                if (
                    is_file_source is not None
                    and not is_camera_source
                    and live_cap.get(cv2.CAP_PROP_POS_FRAMES) > 0
                ):
                    print("Looping video source...")
                    live_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                elif is_camera_source:
                    print(
                        f"Error reading frame from camera index {camera_index}. Stream may have ended."
                    )
                    yield from yield_error_frame(f"Camera {camera_index} Error")
                    break
                else:
                    print("End of live stream source or read error.")
                    break

            processed_frame, frame_status, people_count = process_media_content(
                frame, frame_width, frame_height, frame_num, is_live_stream=True
            )

            if processed_frame is None:
                print(f"Warning: Skipping live frame {frame_num} processing failure.")
                frame_num += 1
                continue

            ret_enc, buffer = cv2.imencode(".jpg", processed_frame)
            if not ret_enc:
                print(f"Error encoding live frame {frame_num}.")
                frame_num += 1
                continue
            frame_bytes = buffer.tobytes()
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
            )

            frame_num += 1

    except Exception as live_err:
        print(
            f"!!! ERROR during live stream generation for index {camera_index}: {live_err}"
        )
        err_msg = f"Stream Error: {type(live_err).__name__}"

        with live_status_lock:
            live_status_data["status"] = err_msg
            live_status_data["persons"] = 0
        status_update_queue.put(True)
        yield from yield_error_frame(err_msg)
    finally:
        if live_cap and live_cap.isOpened():
            live_cap.release()
        print(f"Live stream generator finished for index {camera_index}.")

        with live_status_lock:
            live_status_data["status"] = "Stream Ended"
            live_status_data["persons"] = 0
        status_update_queue.put(True)


@app.route("/live")
def live_route():
    """Serves the live stream page (live.html)."""
    connect_fluvio()
    return render_template("live.html")


@app.route("/video_feed")
def video_feed_route():
    """Provides the MJPEG video stream, accepting a camera index."""
    try:

        cam_index = int(request.args.get("camera", 0))
    except ValueError:
        cam_index = 0

    return Response(
        generate_live_frames(camera_index=cam_index),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


def generate_status_updates():
    """Generator function to send live status updates via SSE."""
    print("SSE client connected for status updates.")
    last_sent_status = None
    try:
        while True:

            status_update_queue.get()
            current_status = None
            with live_status_lock:
                current_status = live_status_data.copy()

            if current_status != last_sent_status:
                json_data = json.dumps(current_status)
                yield f"data: {json_data}\n\n"
                last_sent_status = current_status

            status_update_queue.task_done()

            time.sleep(0.1)

    except GeneratorExit:
        print("SSE client disconnected.")
    finally:
        print("SSE status update generator finished.")

        while not status_update_queue.empty():
            try:
                status_update_queue.get_nowait()
                status_update_queue.task_done()
            except Exception:
                break


@app.route("/stream_status")
def stream_status_route():
    """Provides the SSE stream for live status updates."""
    return Response(generate_status_updates(), mimetype="text/event-stream")


if __name__ == "__main__":
    print("--- Initializing Stampede Prediction Application (YOLOv11) ---")

    connect_fluvio()

    if yolo_model is None:
        print("!!! WARNING: YOLO model failed to load. Processing will fail.")
    else:
        print("+++ YOLO model appears loaded.")

    print("--- Starting Flask Development Server ---")
    try:

        app.run(
            debug=True, host="0.0.0.0", port=5000, use_reloader=False, threaded=True
        )
    except Exception as run_e:
        print(f"!!! FATAL ERROR: Flask application failed to start: {run_e}")
    finally:
        print("--- Application Shutting Down ---")
