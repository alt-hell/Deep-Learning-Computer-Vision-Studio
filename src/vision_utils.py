import base64
import io
import cv2
import numpy as np
from PIL import Image
from skimage import data as skdata


def get_builtin_images():
    """Return the 5 benchmark RGB images as BGR arrays (matching OpenCV convention)."""
    names = ["astronaut", "coffee", "chelsea", "rocket", "colorwheel"]
    imgs = [
        skdata.astronaut(),
        skdata.coffee(),
        skdata.chelsea(),
        skdata.rocket(),
        skdata.colorwheel(),
    ]
    return {name: cv2.cvtColor(img, cv2.COLOR_RGB2BGR) for name, img in zip(names, imgs)}


def run_opencv_pipeline(
    bgr_img: np.ndarray,
    size: int = 256,
    hsv_lower=(0, 90, 60),
    hsv_upper=(22, 255, 255),
    morph_k: int = 5,
    morph_iters: int = 1,
    edge_mode: str = "Sobel",
    canny_low: int = 60,
    canny_high: int = 150,
    use_clahe: bool = False,
    scale_factor: float = 1.1,
    min_neighbors: int = 5,
    verify_eyes: bool = False,
):
    """Run baseline or enhanced OpenCV pipeline and return RGB visual panels + telemetry."""
    resized = cv2.resize(bgr_img, (size, size))

    if use_clahe:
        lab = cv2.cvtColor(resized, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
        l_eq = clahe.apply(l_ch)
        working_bgr = cv2.cvtColor(cv2.merge([l_eq, a_ch, b_ch]), cv2.COLOR_LAB2BGR)
    else:
        working_bgr = resized.copy()

    hsv = cv2.cvtColor(working_bgr, cv2.COLOR_BGR2HSV)
    lower = np.array(hsv_lower, dtype=np.uint8)
    upper = np.array(hsv_upper, dtype=np.uint8)
    raw_mask = cv2.inRange(hsv, lower, upper)
    masked_bgr = cv2.bitwise_and(working_bgr, working_bgr, mask=raw_mask)

    k = max(1, int(morph_k))
    if k % 2 == 0:
        k += 1
    kernel = np.ones((k, k), np.uint8)
    eroded = cv2.erode(raw_mask, kernel, iterations=morph_iters)
    cleaned_mask = cv2.dilate(eroded, kernel, iterations=morph_iters)

    gray = cv2.cvtColor(working_bgr, cv2.COLOR_BGR2GRAY)
    if edge_mode == "Canny":
        edges = cv2.Canny(gray, canny_low, canny_high)
    else:
        sx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        edges = cv2.convertScaleAbs(cv2.magnitude(sx, sy))

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    eye_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_eye.xml"
    )

    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=float(scale_factor), minNeighbors=int(min_neighbors)
    )

    face_draw = working_bgr.copy()
    verified_count = 0
    raw_count = len(faces)

    for (x, y, w, h) in faces:
        roi_gray = gray[y : y + h, x : x + w]
        eyes = eye_cascade.detectMultiScale(roi_gray, scaleFactor=1.1, minNeighbors=3)
        if verify_eyes and len(eyes) == 0:
            cv2.rectangle(face_draw, (x, y), (x + w, y + h), (160, 145, 130), 1)
            cv2.putText(
                face_draw,
                "Rejected (0 eyes)",
                (x, max(y - 6, 12)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (160, 145, 130),
                1,
            )
            continue

        verified_count += 1
        cv2.rectangle(face_draw, (x, y), (x + w, y + h), (158, 91, 43), 2)
        cv2.putText(
            face_draw,
            f"Face ({len(eyes)} eyes)" if verify_eyes else "Face",
            (x, max(y - 8, 12)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (158, 91, 43),
            2,
        )
        if verify_eyes:
            for (ex, ey, ew, eh) in eyes[:2]:
                cv2.rectangle(
                    face_draw, (x + ex, y + ey), (x + ex + ew, y + ey + eh), (217, 173, 137), 1
                )

    mask_coverage = float(np.mean(cleaned_mask > 0) * 100.0)
    edge_density = float(np.mean(edges > 30) * 100.0)

    return {
        "original_rgb": cv2.cvtColor(working_bgr, cv2.COLOR_BGR2RGB),
        "hsv_rgb": hsv,
        "masked_rgb": cv2.cvtColor(masked_bgr, cv2.COLOR_BGR2RGB),
        "morphology_gray": cleaned_mask,
        "edges_gray": edges,
        "faces_rgb": cv2.cvtColor(face_draw, cv2.COLOR_BGR2RGB),
        "raw_faces": raw_count,
        "verified_faces": verified_count if verify_eyes else raw_count,
        "mask_coverage_pct": mask_coverage,
        "edge_density_pct": edge_density,
    }


def preprocess_drawn_digit(data_url_or_pil) -> np.ndarray:
    """Convert canvas data URL or uploaded PIL image into MNIST-normalized (1, 28, 28, 1) tensor."""
    if isinstance(data_url_or_pil, str):
        _, encoded = data_url_or_pil.split(",", 1)
        img_bytes = base64.b64decode(encoded)
        pil_img = Image.open(io.BytesIO(img_bytes)).convert("L")
    else:
        pil_img = data_url_or_pil.convert("L")

    arr = np.array(pil_img, dtype=np.float32)

    # Auto-invert if background is bright (e.g. uploaded black-on-white digit)
    if np.mean(arr) > 127.0:
        arr = 255.0 - arr

    # Threshold weak noise
    arr[arr < 20.0] = 0.0
    if np.max(arr) == 0:
        return np.zeros((1, 28, 28, 1), dtype=np.float32)

    # Crop tight bounding box
    ys, xs = np.where(arr > 20.0)
    y_min, y_max = ys.min(), ys.max() + 1
    x_min, x_max = xs.min(), xs.max() + 1
    crop = arr[y_min:y_max, x_min:x_max]

    # Scale longest side to 20 px preserving aspect ratio
    h, w = crop.shape
    if h > w:
        new_h = 20
        new_w = max(1, int(round(w * (20.0 / h))))
    else:
        new_w = 20
        new_h = max(1, int(round(h * (20.0 / w))))

    resized = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_AREA)

    # Place centered in 28x28 using center of mass
    canvas = np.zeros((28, 28), dtype=np.float32)
    top = (28 - new_h) // 2
    left = (28 - new_w) // 2
    canvas[top : top + new_h, left : left + new_w] = resized

    total_mass = canvas.sum()
    if total_mass > 0:
        yy, xx = np.indices((28, 28))
        cy = (yy * canvas).sum() / total_mass
        cx = (xx * canvas).sum() / total_mass
        shift_y = int(round(13.5 - cy))
        shift_x = int(round(13.5 - cx))
        M = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
        canvas = cv2.warpAffine(canvas, M, (28, 28), borderValue=0.0)

    canvas = np.clip(canvas / 255.0, 0.0, 1.0)
    return canvas.reshape(1, 28, 28, 1)
