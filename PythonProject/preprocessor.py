"""
preprocessor.py — Zaawansowany preprocessing obrazów pisma ręcznego.

Pipeline:
  1. Wczytanie + konwersja do RGB
  2. Skalowanie (DPI normalization)
  3. Wyrównanie ostrości (unsharp masking)
  4. Usunięcie szumu (Non-local Means Denoising)
  5. Wyrównanie histogramu (CLAHE)
  6. Binaryzacja adaptacyjna (Sauvola / Otsu)
  7. Prostowanie (deskew) przez analizę kąta
  8. Usunięcie marginesów (crop)
  9. (Opcjonalnie) Segmentacja linii projekcją poziomą
"""

import cv2
import numpy as np
from pathlib import Path
from PIL import Image, ImageFilter, ImageEnhance
from typing import List, Tuple, Optional
import math


class ImagePreprocessor:
    """Kompleksowy preprocessing obrazów z pismem ręcznym."""

    TARGET_HEIGHT = 384      # TrOCR oczekuje kwadratowych lub wąskich pasków
    MIN_LINE_HEIGHT = 20     # minimalna wysokość linii (px) przy segmentacji
    PADDING = 10             # padding przy cropie linii

    # ------------------------------------------------------------------ #
    #  PUBLICZNE API                                                        #
    # ------------------------------------------------------------------ #

    def process(
        self,
        image_path: Path,
        segment_lines: bool = False,
        save_debug: Optional[str] = None,
        verbose: bool = False
    ) -> Tuple[List[Image.Image], dict]:
        """
        Główna metoda preprocessingu.

        Zwraca:
            (lista obrazów PIL, słownik info diagnostycznego)
        """
        info = {}
        img_cv = self._load_cv(image_path)
        h_orig, w_orig = img_cv.shape[:2]
        info["rozmiar_oryg"] = f"{w_orig}×{h_orig}"

        # 1. Skalowanie do rozsądnej rozdzielczości
        img_cv, scale = self._normalize_resolution(img_cv)
        info["skala"] = f"{scale:.2f}×"

        # 2. Konwersja do skali szarości
        gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)

        # 3. Unsharp masking — wyostrzenie krawędzi liter
        gray = self._unsharp_mask(gray, strength=1.5)
        info["wyostrzenie"] = "unsharp mask ×1.5"

        # 4. Usunięcie szumu (NL-Means)
        gray = cv2.fastNlMeansDenoising(gray, h=10, templateWindowSize=7, searchWindowSize=21)
        info["odszumianie"] = "NL-Means (h=10)"

        # 5. CLAHE — wyrównanie lokalnego kontrastu
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        gray = clahe.apply(gray)
        info["kontrast"] = "CLAHE (clip=2.5)"

        # 6. Binaryzacja
        binary = self._binarize(gray)
        info["binaryzacja"] = "Sauvola (adaptacyjna)"

        # 7. Deskew — prostowanie pochylonych linii
        angle = self._detect_skew(binary)
        if abs(angle) > 0.5:
            binary = self._rotate(binary, angle)
            gray = self._rotate(gray, angle)
            img_cv = self._rotate(img_cv, angle)
            info["deskew"] = f"{angle:.2f}°"
        else:
            info["deskew"] = "niepotrzebny"

        # 8. Crop marginesów
        binary_cropped, crop_box = self._crop_margins(binary)
        x, y, w, h = crop_box
        gray_cropped = gray[y:y+h, x:x+w]
        info["crop"] = f"({x},{y}) {w}×{h}"

        # Zapis debug
        if save_debug:
            self._save_debug(image_path, binary_cropped, gray_cropped, save_debug)

        # 9. Segmentacja linii lub zwrot całości
        if segment_lines:
            lines = self._segment_lines(gray_cropped, binary_cropped)
            info["linie"] = f"wykryto {len(lines)}"
            pil_images = [self._to_pil(l) for l in lines] if lines else [self._to_pil(gray_cropped)]
        else:
            pil_images = [self._to_pil(gray_cropped)]
            info["linie"] = "bez segmentacji"

        return pil_images, info

    def load_only(self, image_path: Path) -> Image.Image:
        """Wczytaj obraz bez preprocessingu (tryb --no-preprocess)."""
        return Image.open(image_path).convert("RGB")

    # ------------------------------------------------------------------ #
    #  PREPROCESSING — SZCZEGÓŁY                                           #
    # ------------------------------------------------------------------ #

    def _load_cv(self, path: Path) -> np.ndarray:
        img = cv2.imread(str(path))
        if img is None:
            raise ValueError(f"Nie można wczytać obrazu: {path}")
        return img

    def _normalize_resolution(self, img: np.ndarray) -> Tuple[np.ndarray, float]:
        """Skaluj do min. 1200px szerokości (lepszy OCR na małych obrazach)."""
        h, w = img.shape[:2]
        target_w = max(w, 1200)
        scale = target_w / w
        if scale > 1.05:
            new_w = int(w * scale)
            new_h = int(h * scale)
            img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
        else:
            scale = 1.0
        return img, scale

    def _unsharp_mask(self, gray: np.ndarray, strength: float = 1.5) -> np.ndarray:
        blurred = cv2.GaussianBlur(gray, (0, 0), 3)
        sharpened = cv2.addWeighted(gray, 1 + strength, blurred, -strength, 0)
        return np.clip(sharpened, 0, 255).astype(np.uint8)

    def _binarize(self, gray: np.ndarray) -> np.ndarray:
        """
        Adaptacyjna binaryzacja metodą Sauvola (aproksymacja przez OpenCV).
        Fallback: Otsu jeśli obraz jest zbyt mały.
        """
        h, w = gray.shape
        if h < 50 or w < 50:
            _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            return binary

        # Sauvola: window = 25px, k = 0.2
        block = max(25, min(h // 8, w // 8) | 1)  # musi być nieparzyste
        block = block if block % 2 == 1 else block + 1

        binary = cv2.adaptiveThreshold(
            gray, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            block, 10
        )
        # Morphological cleanup — usuń drobne artefakty
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        return binary

    def _detect_skew(self, binary: np.ndarray) -> float:
        """
        Wykryj kąt pochylenia tekstu przez minimalizację wariancji
        projekcji poziomej (Horizontal Projection Profile).
        """
        best_angle = 0.0
        best_score = float("inf")

        for angle in np.arange(-15, 15.5, 0.5):
            rotated = self._rotate(binary, angle)
            # Projekcja pozioma
            proj = np.sum(rotated == 0, axis=1)
            # Minimalizacja odchylenia standardowego projekcji = tekst wyrównany
            score = -np.var(proj)   # większa wariancja = lepiej wyrównane linie
            if score < best_score:
                best_score = score
                best_angle = angle

        return best_angle

    def _rotate(self, img: np.ndarray, angle: float) -> np.ndarray:
        h, w = img.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        fill = 255 if len(img.shape) == 2 else (255, 255, 255)
        rotated = cv2.warpAffine(img, M, (w, h),
                                  flags=cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_CONSTANT,
                                  borderValue=fill)
        return rotated

    def _crop_margins(self, binary: np.ndarray) -> Tuple[np.ndarray, Tuple]:
        """Wytnij marginesy — znajdź bounding box czarnych pikseli."""
        # Odwróć: piksele tekstu = białe dla findContours
        inv = cv2.bitwise_not(binary)
        coords = cv2.findNonZero(inv)

        if coords is None:
            h, w = binary.shape
            return binary, (0, 0, w, h)

        x, y, w, h = cv2.boundingRect(coords)
        pad = 15
        x = max(0, x - pad)
        y = max(0, y - pad)
        w = min(binary.shape[1] - x, w + 2 * pad)
        h = min(binary.shape[0] - y, h + 2 * pad)

        cropped = binary[y:y+h, x:x+w]
        return cropped, (x, y, w, h)

    def _segment_lines(self, gray: np.ndarray, binary: np.ndarray) -> List[np.ndarray]:
        """
        Segmentacja linii tekstu przez Horizontal Projection Profile.
        Zwraca listę wyciętych pasków z poszczególnymi liniami.
        """
        # Projekcja pozioma: liczba czarnych pikseli w każdym wierszu
        projection = np.sum(binary == 0, axis=1)

        # Wygładzenie projekcji
        kernel = np.ones(5) / 5
        projection_smooth = np.convolve(projection, kernel, mode='same')

        # Znajdź progi (gdzie nie ma tekstu)
        threshold = np.max(projection_smooth) * 0.05
        line_mask = projection_smooth > threshold

        # Wyznacz granice linii
        lines = []
        in_line = False
        start = 0

        for i, active in enumerate(line_mask):
            if active and not in_line:
                start = i
                in_line = True
            elif not active and in_line:
                end = i
                if end - start >= self.MIN_LINE_HEIGHT:
                    y1 = max(0, start - self.PADDING)
                    y2 = min(gray.shape[0], end + self.PADDING)
                    lines.append(gray[y1:y2, :])
                in_line = False

        if in_line:
            end = len(line_mask)
            if end - start >= self.MIN_LINE_HEIGHT:
                y1 = max(0, start - self.PADDING)
                lines.append(gray[y1:, :])

        return lines

    def _to_pil(self, img: np.ndarray) -> Image.Image:
        """Konwertuj ndarray OpenCV → PIL RGB."""
        if len(img.shape) == 2:
            pil = Image.fromarray(img, mode='L').convert('RGB')
        else:
            pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

        # Padding do minimalnej wysokości TrOCR
        w, h = pil.size
        if h < 64:
            new_img = Image.new('RGB', (w, 64), (255, 255, 255))
            new_img.paste(pil, (0, (64 - h) // 2))
            pil = new_img

        return pil

    def _save_debug(self, original_path: Path, binary: np.ndarray, gray: np.ndarray, out_dir: str):
        import os
        os.makedirs(out_dir, exist_ok=True)
        stem = original_path.stem
        cv2.imwrite(f"{out_dir}/{stem}_binary.png", binary)
        cv2.imwrite(f"{out_dir}/{stem}_gray.png", gray)
