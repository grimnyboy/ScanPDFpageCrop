import cv2
import numpy as np
from pathlib import Path
import os

# --- Помощни функции за четене/запис ---
def imread_unicode(filename):
    try:
        with open(filename, 'rb') as f:
            file_bytes = np.asarray(bytearray(f.read()), dtype=np.uint8)
        return cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    except: return None

def imwrite_unicode(filename, image):
    try:
        ext = os.path.splitext(filename)[1]
        result, encoded = cv2.imencode(ext, image)
        if result:
            with open(filename, 'wb') as f:
                encoded.tofile(f)
            return True
        return False
    except: return False

# --- Основен алгоритъм (БЕЗ ПРОМЕНИ В ЛОГИКАТА) ---
def detect_page_by_color(image, params, debug=False):
    original = image.copy()
    h, w = image.shape[:2]

    # Използваме оригиналните имена: blur_kernel
    blur_kernel = params['blur_kernel']
    if blur_kernel % 2 == 0: blur_kernel += 1
    blurred = cv2.GaussianBlur(image, (blur_kernel, blur_kernel), 0)

    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

    # Използваме оригиналните имена: hsv_lower, hsv_upper
    lower_wood = np.array(params['hsv_lower'])
    upper_wood = np.array(params['hsv_upper'])
    
    wood_mask = cv2.inRange(hsv, lower_wood, upper_wood)
    page_mask = cv2.bitwise_not(wood_mask)

    # Използваме оригиналните имена: morph_kernel
    morph_kernel = params['morph_kernel']
    kernel = np.ones((morph_kernel, morph_kernel), np.uint8)
    page_mask = cv2.morphologyEx(page_mask, cv2.MORPH_CLOSE, kernel)
    page_mask = cv2.morphologyEx(page_mask, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(page_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return None, None

    largest = max(contours, key=cv2.contourArea)
    x, y, ww, hh = cv2.boundingRect(largest)

    # Използваме оригиналните имена: min_size_ratio
    min_size_ratio = params['min_size_ratio']
    if ww < w * min_size_ratio or hh < h * min_size_ratio:
        return None, None

    cropped = original[y:y + hh, x:x + ww]

    debug_img = None
    if debug:
        debug_img = original.copy()
        cv2.rectangle(debug_img, (x, y), (x + ww, y + hh), (0, 255, 0), 5)
        cv2.drawContours(debug_img, [largest], -1, (255, 0, 0), 3)

    return cropped, debug_img

def nothing(x):
    pass

def main():
    work_dir = Path.cwd()
    image_ext = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    image_files = [f for f in work_dir.iterdir() if f.suffix.lower() in image_ext]

    if not image_files:
        print("Няма намерени изображения.")
        return

    img_path = image_files[0]
    image = imread_unicode(str(img_path))
    if image is None: return

    win_name = "Tuning Parameters"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    
    # СЪЗДАВАНЕ НА ПЛЪЗГАЧИ С ОРИГИНАЛНИТЕ ИМЕНА
    cv2.createTrackbar('blur_kernel', win_name, 5, 50, nothing)
    cv2.createTrackbar('morph_kernel', win_name, 7, 50, nothing)
    cv2.createTrackbar('min_size_ratio %', win_name, 30, 95, nothing)
    
    # HSV настройки
    cv2.createTrackbar('H Lower', win_name, 5, 179, nothing)
    cv2.createTrackbar('S Lower', win_name, 50, 255, nothing)
    cv2.createTrackbar('V Lower', win_name, 50, 255, nothing)
    
    cv2.createTrackbar('H Upper', win_name, 35, 179, nothing)
    cv2.createTrackbar('S Upper', win_name, 255, 255, nothing)
    cv2.createTrackbar('V Upper', win_name, 255, 255, nothing)

    print(f"Настройване на: {img_path.name}")
    print("Натиснете 'S' за запис или 'ESC' за изход.")

    while True:
        # Събираме параметрите в речник с оригиналните им ключове
        current_params = {
            'blur_kernel': cv2.getTrackbarPos('blur_kernel', win_name),
            'morph_kernel': cv2.getTrackbarPos('morph_kernel', win_name),
            'min_size_ratio': cv2.getTrackbarPos('min_size_ratio %', win_name) / 100.0,
            'hsv_lower': [
                cv2.getTrackbarPos('H Lower', win_name),
                cv2.getTrackbarPos('S Lower', win_name),
                cv2.getTrackbarPos('V Lower', win_name)
            ],
            'hsv_upper': [
                cv2.getTrackbarPos('H Upper', win_name),
                cv2.getTrackbarPos('S Upper', win_name),
                cv2.getTrackbarPos('V Upper', win_name)
            ]
        }

        # Стартираме детекцията с debug линиите
        cropped, debug_img = detect_page_by_color(image, current_params, debug=True)
        
        display = debug_img if debug_img is not None else image
        cv2.imshow(win_name, display)

        key = cv2.waitKey(1) & 0xFF
        if key == 27: break
        elif key == ord('s'):
            if cropped is not None:
                out_dir = work_dir / "cropped"
                out_dir.mkdir(exist_ok=True)
                imwrite_unicode(str(out_dir / img_path.name), cropped)
                print(f"Записано с параметри: {current_params}")
            break

    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()