import cv2
import numpy as np
from pathlib import Path
import os

def imread_unicode(filename):
    try:
        with open(filename, 'rb') as f:
            file_bytes = np.asarray(bytearray(f.read()), dtype=np.uint8)
        return cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    except: 
        return None

def imwrite_unicode(filename, image):
    try:
        ext = os.path.splitext(filename)[1]
        result, encoded = cv2.imencode(ext, image)
        if result:
            with open(filename, 'wb') as f:
                encoded.tofile(f)
            return True
        return False
    except: 
        return False

def detect_page_by_color(image, params, debug=False):
    """Открива страница чрез HSV цветова сегментация"""
    original = image.copy()
    h, w = image.shape[:2]

    # Валидация на blur_kernel
    blur_kernel = params['blur_kernel']
    if blur_kernel < 1: 
        blur_kernel = 1
    if blur_kernel % 2 == 0: 
        blur_kernel += 1
    
    blurred = cv2.GaussianBlur(image, (blur_kernel, blur_kernel), 0)
    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

    # HSV диапазони за дървената маса
    lower_wood = np.array(params['hsv_lower'])
    upper_wood = np.array(params['hsv_upper'])
    
    # Маска на масата
    wood_mask = cv2.inRange(hsv, lower_wood, upper_wood)
    # Инвертиране за да получим хартията
    page_mask = cv2.bitwise_not(wood_mask)

    # Морфологични операции за почистване
    morph_kernel = params['morph_kernel']
    if morph_kernel < 1: 
        morph_kernel = 1
    
    kernel = np.ones((morph_kernel, morph_kernel), np.uint8)
    page_mask = cv2.morphologyEx(page_mask, cv2.MORPH_CLOSE, kernel)
    page_mask = cv2.morphologyEx(page_mask, cv2.MORPH_OPEN, kernel)

    # Намиране на контури
    contours, _ = cv2.findContours(page_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return None, None

    # Най-голям контур
    largest = max(contours, key=cv2.contourArea)
    x, y, ww, hh = cv2.boundingRect(largest)

    # Проверка на минимален размер
    min_size_ratio = params['min_size_ratio']
    if ww < w * min_size_ratio or hh < h * min_size_ratio:
        return None, None

    # Добавяне на марджин
    margin = params.get('margin', 20)
    x = max(0, x - margin)
    y = max(0, y - margin)
    ww = min(w - x, ww + 2 * margin)
    hh = min(h - y, hh + 2 * margin)

    cropped = original[y:y + hh, x:x + ww]

    debug_img = None
    if debug:
        debug_img = original.copy()
        cv2.rectangle(debug_img, (x, y), (x + ww, y + hh), (0, 255, 0), 5)
        cv2.drawContours(debug_img, [largest], -1, (255, 0, 0), 3)
        
        # Добавяне на информация
        info_text = [
            f"Size: {ww}x{hh}",
            f"Position: ({x}, {y})",
            f"Blur: {blur_kernel}, Morph: {morph_kernel}"
        ]
        y_pos = 40
        for text in info_text:
            cv2.putText(debug_img, text, (20, y_pos), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
            y_pos += 45

    return cropped, debug_img

def process_all_images(params, debug_mode=False):
    """Обработва всички изображения в папката"""
    work_dir = Path.cwd()
    output_dir = work_dir / "cropped"
    output_dir.mkdir(exist_ok=True)
    
    if debug_mode:
        debug_dir = work_dir / "debug"
        debug_dir.mkdir(exist_ok=True)
    
    image_ext = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    image_files = [f for f in work_dir.iterdir() if f.suffix.lower() in image_ext]
    
    if not image_files:
        print("Няма намерени изображения!")
        return
    
    print(f"\nНамерени {len(image_files)} изображения")
    print(f"Използвани параметри:")
    print(f"  blur_kernel: {params['blur_kernel']}")
    print(f"  morph_kernel: {params['morph_kernel']}")
    print(f"  min_size_ratio: {params['min_size_ratio']}")
    print(f"  margin: {params.get('margin', 20)}")
    print(f"  HSV Lower: {params['hsv_lower']}")
    print(f"  HSV Upper: {params['hsv_upper']}")
    print("-" * 60)
    
    success_count = 0
    failed_files = []
    
    for i, img_path in enumerate(image_files, 1):
        print(f"[{i}/{len(image_files)}] {img_path.name}...", end=" ", flush=True)
        
        image = imread_unicode(str(img_path))
        if image is None:
            print("✗ (грешка при четене)")
            failed_files.append(img_path.name)
            continue
        
        cropped, debug_img = detect_page_by_color(image, params, debug=debug_mode)
        
        if cropped is not None:
            output_path = output_dir / img_path.name
            if imwrite_unicode(str(output_path), cropped):
                print("✓")
                success_count += 1
                
                # Запазване на debug изображение
                if debug_mode and debug_img is not None:
                    debug_path = debug_dir / f"debug_{img_path.name}"
                    imwrite_unicode(str(debug_path), debug_img)
            else:
                print("✗ (грешка при запис)")
                failed_files.append(img_path.name)
        else:
            print("✗ (не е открита страница)")
            failed_files.append(img_path.name)
    
    print("-" * 60)
    print(f"\nРЕЗУЛТАТИ:")
    print(f"  Успешни: {success_count}/{len(image_files)}")
    
    if failed_files:
        print(f"  Неуспешни ({len(failed_files)}):")
        for fname in failed_files[:20]:
            print(f"    - {fname}")
        if len(failed_files) > 20:
            print(f"    ... и още {len(failed_files) - 20}")

def main():
    print("=" * 60)
    print("BATCH ОБРАБОТКА НА СНИМКИ С HSV ЦВЕТОВА СЕГМЕНТАЦИЯ")
    print("=" * 60)
    
    # Параметри по подразбиране (от вашия код)
    default_params = {
        'blur_kernel': 5,
        'morph_kernel': 7,
        'min_size_ratio': 0.30,
        'margin': 20,
        'hsv_lower': [5, 50, 50],
        'hsv_upper': [35, 255, 255]
    }
    
    print("\nИзползване на параметри по подразбиране:")
    print("  blur_kernel: 5")
    print("  morph_kernel: 7")
    print("  min_size_ratio: 30%")
    print("  margin: 20 пиксела")
    print("  HSV Lower: [5, 50, 50] (за кафява маса)")
    print("  HSV Upper: [35, 255, 255]")
    
    choice = input("\n1 - Използвай тези настройки\n2 - Настрой ръчно\nИзбор [1]: ").strip()
    
    if choice == "2":
        print("\nВъведете параметри (Enter за default):")
        
        blur = input(f"  blur_kernel [5]: ").strip()
        default_params['blur_kernel'] = int(blur) if blur else 5
        
        morph = input(f"  morph_kernel [7]: ").strip()
        default_params['morph_kernel'] = int(morph) if morph else 7
        
        ratio = input(f"  min_size_ratio % [30]: ").strip()
        default_params['min_size_ratio'] = (int(ratio) if ratio else 30) / 100.0
        
        margin = input(f"  margin [20]: ").strip()
        default_params['margin'] = int(margin) if margin else 20
        
        print("\n  HSV Lower (цвят на маса):")
        h_low = input(f"    H [5]: ").strip()
        s_low = input(f"    S [50]: ").strip()
        v_low = input(f"    V [50]: ").strip()
        default_params['hsv_lower'] = [
            int(h_low) if h_low else 5,
            int(s_low) if s_low else 50,
            int(v_low) if v_low else 50
        ]
        
        print("\n  HSV Upper:")
        h_up = input(f"    H [35]: ").strip()
        s_up = input(f"    S [255]: ").strip()
        v_up = input(f"    V [255]: ").strip()
        default_params['hsv_upper'] = [
            int(h_up) if h_up else 35,
            int(s_up) if s_up else 255,
            int(v_up) if v_up else 255
        ]
    
    debug = input("\nDebug режим (запазва визуализации)? [n]: ").strip().lower()
    debug_mode = debug in ['y', 'yes', 'да', 'd']
    
    confirm = input("\nНачало на обработка? [Enter]: ").strip()
    if confirm.lower() in ['n', 'no', 'не']:
        print("Отменено.")
        return
    
    process_all_images(default_params, debug_mode)
    
    print("\n" + "=" * 60)
    print("ГОТОВО!")
    print("=" * 60)

if __name__ == "__main__":
    main()