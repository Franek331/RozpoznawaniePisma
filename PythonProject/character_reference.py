"""
character_reference.py — Personalizacja OCR na podstawie próbki pisma.

Jak to działa:
  1. Wczytaj config.png z odręcznie napisanym alfabetem osoby
  2. Segmentuj obraz na pojedyncze znaki (OpenCV contours)
  3. Wyciągnij embeddingi każdego znaku przez ViT encoder TrOCR
  4. Podczas rozpoznawania — porównaj znaki wejściowe z referencją
     metodą cosine similarity i popraw wynik gdy TrOCR nie jest pewny

Format config.png:
  ┌──────────────────────────────────────────────────┐
  │  A  B  C  D  E  F  G  H  I  J  K  L  M          │
  │  N  O  P  Q  R  S  T  U  V  W  X  Y  Z          │
  │  a  b  c  d  e  f  g  h  i  j  k  l  m          │
  │  n  o  p  q  r  s  t  u  v  w  x  y  z          │
  │  0  1  2  3  4  5  6  7  8  9                    │
  └──────────────────────────────────────────────────┘

  Możesz też napisać tylko wybrane litery jeśli podasz
  --config-chars "AaBbCc..." odpowiadający kolejności w obrazie.
"""

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import json
import pickle


# Domyślna kolejność znaków jeśli nie podano --config-chars
DEFAULT_CHAR_ORDER = (
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "abcdefghijklmnopqrstuvwxyz"
    "0123456789"
    "ĄąĆćĘęŁłŃńÓóŚśŹźŻż"   # polskie ogonki
    "ÄäÖöÜüß"               # niemieckie umlauty
)

# Próg cosine similarity — poniżej tego nie korygujemy
SIMILARITY_THRESHOLD = 0.65
# Próg pewności TrOCR — poniżej tego używamy referencji
TROCR_CONFIDENCE_THRESHOLD = 0.55


class CharacterReference:
    """
    Baza referencyjnych embeddingi znaków z próbki pisma danej osoby.
    """

    def __init__(self, processor, model, device: torch.device, console=None):
        self.processor = processor
        self.model = model
        self.device = device
        self.console = console

        # Słownik: znak → tensor embeddingu (uśredniony z próbek)
        self.embeddings: Dict[str, torch.Tensor] = {}
        # Słownik: znak → lista tensorów (wiele próbek tego samego znaku)
        self.raw_embeddings: Dict[str, List[torch.Tensor]] = {}
        # Czy baza jest załadowana
        self.is_loaded = False

    # ------------------------------------------------------------------ #
    #  BUDOWANIE BAZY REFERENCJI                                           #
    # ------------------------------------------------------------------ #

    def build_from_image(
        self,
        config_path: Path,
        char_order: Optional[str] = None,
        cache_path: Optional[Path] = None
    ) -> dict:
        """
        Zbuduj bazę embeddingi z obrazu config.png.

        Parametry:
            config_path:  ścieżka do config.png z alfabetem
            char_order:   kolejność znaków w obrazie (str) lub None = auto
            cache_path:   gdzie zapisać cache embeddingi (przyspiesza kolejne uruchomienia)

        Zwraca:
            słownik info: ile znaków wczytano, diagnostyka
        """
        info = {}

        # Sprawdź cache
        if cache_path and cache_path.exists():
            loaded = self._load_cache(cache_path)
            if loaded:
                info["źródło"] = f"cache ({cache_path.name})"
                info["znaki"] = len(self.embeddings)
                self.is_loaded = True
                return info

        if self.console:
            self.console.print(f"  [cyan]→ Ładowanie próbki pisma:[/] {config_path.name}")

        # Wczytaj i preprocessuj obraz
        img_cv = cv2.imread(str(config_path))
        if img_cv is None:
            raise ValueError(f"Nie można otworzyć config.png: {config_path}")

        gray, binary = self._preprocess_config(img_cv)

        # Segmentuj na linie, potem na znaki
        char_images = self._segment_characters(gray, binary)
        info["wykryte_znaki"] = len(char_images)

        if self.console:
            self.console.print(f"  [dim]Segmentacja:[/] wykryto {len(char_images)} znaków")

        # Przypisz znaki do etykiet
        chars = char_order if char_order else DEFAULT_CHAR_ORDER
        labeled = self._assign_labels(char_images, chars)
        info["oznaczone"] = len(labeled)

        # Wyciągnij embeddingi przez ViT encoder
        if self.console:
            self.console.print(f"  [dim]Ekstrakcja embeddingi...[/]")

        self._extract_embeddings(labeled)

        info["w_bazie"] = len(self.embeddings)
        info["znaki_list"] = "".join(sorted(self.embeddings.keys()))
        self.is_loaded = True

        # Zapisz cache
        if cache_path:
            self._save_cache(cache_path)
            info["cache"] = str(cache_path)

        return info

    # ------------------------------------------------------------------ #
    #  KOREKCJA TEKSTU PRZEZ REFERENCJĘ                                    #
    # ------------------------------------------------------------------ #

    def correct_text(
        self,
        original_text: str,
        input_image: Image.Image,
        trocr_confidence: float
    ) -> Tuple[str, float]:
        """
        Popraw tekst TrOCR używając referencji pisma.

        Logika:
          - Jeśli confidence TrOCR jest wysoka (>0.55) — nie ruszamy tekstu
          - Jeśli niska — segmentujemy znaki z obrazu i dopasowujemy do bazy
          - Zwróć poprawiony tekst i nową confidence

        Zwraca:
            (poprawiony_tekst, confidence)
        """
        if not self.is_loaded or not self.embeddings:
            return original_text, trocr_confidence

        if trocr_confidence >= TROCR_CONFIDENCE_THRESHOLD:
            return original_text, trocr_confidence

        # Segmentuj znaki z obrazu wejściowego
        img_cv = self._pil_to_cv(input_image)
        gray, binary = self._preprocess_config(img_cv)
        char_images = self._segment_characters(gray, binary)

        if not char_images:
            return original_text, trocr_confidence

        # Rozpoznaj każdy znak przez porównanie z referencją
        recognized_chars = []
        char_confidences = []

        for char_img in char_images:
            char_pil = self._cv_to_pil(char_img)
            embedding = self._get_embedding(char_pil)
            best_char, similarity = self._find_best_match(embedding)

            if similarity >= SIMILARITY_THRESHOLD:
                recognized_chars.append(best_char)
                char_confidences.append(similarity)

        if not recognized_chars:
            return original_text, trocr_confidence

        reference_text = "".join(recognized_chars)
        avg_confidence = sum(char_confidences) / len(char_confidences)

        # Wybierz lepszy wynik: TrOCR vs referencja
        # Używamy dłuższego i bardziej pewnego
        if len(reference_text) > 0 and avg_confidence > trocr_confidence:
            # Zastosuj inteligentne scalenie: zachowaj TrOCR ale popraw
            # znaki o niskiej pewności
            merged = self._merge_results(
                original_text, reference_text,
                trocr_confidence, avg_confidence
            )
            return merged, max(trocr_confidence, avg_confidence * 0.9)

        return original_text, trocr_confidence

    # ------------------------------------------------------------------ #
    #  SEGMENTACJA ZNAKÓW                                                   #
    # ------------------------------------------------------------------ #

    def _preprocess_config(self, img_cv: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Preprocessing obrazu config.png."""
        # Skaluj do rozsądnej rozdzielczości
        h, w = img_cv.shape[:2]
        if w < 800:
            scale = 800 / w
            img_cv = cv2.resize(img_cv, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)

        gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)

        # Unsharp mask
        blurred = cv2.GaussianBlur(gray, (0, 0), 2)
        gray = cv2.addWeighted(gray, 1.8, blurred, -0.8, 0)
        gray = np.clip(gray, 0, 255).astype(np.uint8)

        # NL-Means denoising
        gray = cv2.fastNlMeansDenoising(gray, h=8)

        # Adaptacyjna binaryzacja
        block = 25
        binary = cv2.adaptiveThreshold(
            gray, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            block, 12
        )

        # Morphological cleanup
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

        return gray, binary

    def _segment_characters(
        self,
        gray: np.ndarray,
        binary: np.ndarray
    ) -> List[np.ndarray]:
        """
        Segmentuj obraz na pojedyncze znaki.

        Strategia:
          1. Znajdź kontury blobów (odwrócony obraz)
          2. Filtruj po rozmiarze (zbyt małe = szum, zbyt duże = blok tekstu)
          3. Sortuj lewo→prawo, góra→dół (porządek czytania)
          4. Grupuj w linie (bliska współrzędna Y)
        """
        inv = cv2.bitwise_not(binary)

        # Dilate lekko żeby połączyć części tej samej litery (np. i z kropką)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 5))
        dilated = cv2.dilate(inv, kernel, iterations=1)

        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        h_img, w_img = gray.shape
        min_area = (h_img * w_img) * 0.0003   # min 0.03% obrazu
        max_area = (h_img * w_img) * 0.05     # max 5% obrazu

        bboxes = []
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            area = w * h
            aspect = w / h if h > 0 else 0

            # Filtruj: zbyt małe, zbyt duże, zbyt szerokie
            if area < min_area or area > max_area:
                continue
            if aspect > 4.0 or aspect < 0.1:
                continue
            if h < 10 or w < 5:
                continue

            bboxes.append((x, y, w, h))

        if not bboxes:
            return []

        # Grupuj w linie (sortuj po Y, grupuj gdy dY < połowa średniej wys.)
        avg_h = np.median([b[3] for b in bboxes])
        line_thresh = avg_h * 0.6

        bboxes_sorted = sorted(bboxes, key=lambda b: (b[1], b[0]))

        lines = []
        current_line = [bboxes_sorted[0]]

        for bbox in bboxes_sorted[1:]:
            y_diff = abs(bbox[1] - current_line[-1][1])
            if y_diff < line_thresh:
                current_line.append(bbox)
            else:
                lines.append(sorted(current_line, key=lambda b: b[0]))
                current_line = [bbox]
        lines.append(sorted(current_line, key=lambda b: b[0]))

        # Wytnij obrazy znaków z paddingiem
        char_images = []
        PAD = 4
        for line in lines:
            for (x, y, w, h) in line:
                x1 = max(0, x - PAD)
                y1 = max(0, y - PAD)
                x2 = min(gray.shape[1], x + w + PAD)
                y2 = min(gray.shape[0], y + h + PAD)
                char_crop = gray[y1:y2, x1:x2]
                char_images.append(char_crop)

        return char_images

    def _assign_labels(
        self,
        char_images: List[np.ndarray],
        chars: str
    ) -> List[Tuple[str, np.ndarray]]:
        """
        Przypisz etykiety (znaki) do segmentowanych obrazów.
        Jeśli jest za dużo wykrytych blobów — dopasowuje ile się da.
        """
        labeled = []
        n = min(len(char_images), len(chars))

        if n < len(char_images) * 0.5 and self.console:
            self.console.print(
                f"  [yellow]⚠ Wykryto {len(char_images)} blobów, "
                f"oczekiwano ~{len(chars)} znaków. "
                f"Sprawdź jakość config.png.[/]"
            )

        for i in range(n):
            labeled.append((chars[i], char_images[i]))

        return labeled

    # ------------------------------------------------------------------ #
    #  EMBEDDINGI PRZEZ VIT ENCODER                                         #
    # ------------------------------------------------------------------ #

    @torch.no_grad()
    def _get_embedding(self, pil_image: Image.Image) -> torch.Tensor:
        """
        Wyciągnij embedding znaku przez encoder ViT (część TrOCR).
        Zwraca wektor embededdingu (średnia po patch tokenach).
        """
        # Przygotuj input dla procesora TrOCR
        pixel_values = self.processor(
            images=pil_image.convert("RGB"),
            return_tensors="pt"
        ).pixel_values.to(self.device)

        # Uruchom tylko encoder (ViT) — bez decodera (szybciej!)
        encoder_outputs = self.model.encoder(pixel_values)
        # Kształt: (1, num_patches+1, hidden_size)
        hidden_states = encoder_outputs.last_hidden_state

        # CLS token (indeks 0) jako reprezentacja całego obrazu znaku
        cls_embedding = hidden_states[:, 0, :]  # (1, hidden_size)

        # Normalizuj (cosine similarity wymaga wektorów jednostkowych)
        embedding = F.normalize(cls_embedding.squeeze(0), dim=0)
        return embedding.cpu()

    def _extract_embeddings(self, labeled: List[Tuple[str, np.ndarray]]):
        """Wyciągnij i zapisz embeddingi dla wszystkich oznaczonych znaków."""
        for char, img_cv in labeled:
            pil = self._cv_to_pil(img_cv)
            emb = self._get_embedding(pil)

            if char not in self.raw_embeddings:
                self.raw_embeddings[char] = []
            self.raw_embeddings[char].append(emb)

        # Uśrednij embeddingi jeśli mamy wiele próbek tego samego znaku
        for char, emb_list in self.raw_embeddings.items():
            stacked = torch.stack(emb_list, dim=0)
            mean_emb = stacked.mean(dim=0)
            self.embeddings[char] = F.normalize(mean_emb, dim=0)

    def _find_best_match(
        self,
        query_embedding: torch.Tensor
    ) -> Tuple[str, float]:
        """
        Znajdź znak z bazy najbardziej podobny do podanego embeddingu.
        Zwraca (znak, cosine_similarity).
        """
        best_char = "?"
        best_sim = -1.0

        for char, ref_emb in self.embeddings.items():
            sim = torch.dot(query_embedding, ref_emb).item()
            if sim > best_sim:
                best_sim = sim
                best_char = char

        return best_char, best_sim

    # ------------------------------------------------------------------ #
    #  SCALANIE WYNIKÓW                                                     #
    # ------------------------------------------------------------------ #

    def _merge_results(
        self,
        trocr_text: str,
        ref_text: str,
        trocr_conf: float,
        ref_conf: float
    ) -> str:
        """
        Inteligentne scalenie wyników TrOCR i referencji.
        Dłuższy tekst traktujemy jako bardziej kompletny.
        """
        # Jeśli długości zbliżone — połącz znak po znaku
        if abs(len(trocr_text) - len(ref_text)) <= 2:
            result = []
            for i in range(min(len(trocr_text), len(ref_text))):
                t_char = trocr_text[i]
                r_char = ref_text[i]
                # Wybierz znak z wyższą confidence
                if trocr_conf > ref_conf:
                    result.append(t_char)
                else:
                    result.append(r_char)
            # Dodaj resztę z dłuższego
            if len(trocr_text) > len(ref_text):
                result.append(trocr_text[len(ref_text):])
            elif len(ref_text) > len(trocr_text):
                result.append(ref_text[len(trocr_text):])
            return "".join(result)

        # Jeśli znacznie różne — wybierz ten z wyższą confidence
        return trocr_text if trocr_conf >= ref_conf else ref_text

    # ------------------------------------------------------------------ #
    #  CACHE                                                                #
    # ------------------------------------------------------------------ #

    def _save_cache(self, path: Path):
        """Zapisz embeddingi do pliku cache (pickle)."""
        try:
            data = {
                "embeddings": {k: v.numpy() for k, v in self.embeddings.items()},
                "version": "1.0"
            }
            with open(path, "wb") as f:
                pickle.dump(data, f)
        except Exception as e:
            if self.console:
                self.console.print(f"  [yellow]⚠ Nie można zapisać cache: {e}[/]")

    def _load_cache(self, path: Path) -> bool:
        """Wczytaj embeddingi z cache. Zwraca True jeśli sukces."""
        try:
            with open(path, "rb") as f:
                data = pickle.load(f)
            if data.get("version") != "1.0":
                return False
            import numpy as np
            self.embeddings = {
                k: torch.tensor(v) for k, v in data["embeddings"].items()
            }
            return True
        except Exception:
            return False

    # ------------------------------------------------------------------ #
    #  KONWERSJE                                                            #
    # ------------------------------------------------------------------ #

    def _pil_to_cv(self, pil_image: Image.Image) -> np.ndarray:
        arr = np.array(pil_image.convert("RGB"))
        return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)

    def _cv_to_pil(self, img_cv: np.ndarray) -> Image.Image:
        if len(img_cv.shape) == 2:
            pil = Image.fromarray(img_cv, mode='L').convert('RGB')
        else:
            pil = Image.fromarray(cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB))

        # Pad do minimalnego rozmiaru TrOCR
        w, h = pil.size
        if h < 64 or w < 64:
            size = max(64, w, h)
            padded = Image.new('RGB', (size, size), (255, 255, 255))
            padded.paste(pil, ((size - w) // 2, (size - h) // 2))
            pil = padded

        return pil

    # ------------------------------------------------------------------ #
    #  DIAGNOSTYKA                                                          #
    # ------------------------------------------------------------------ #

    def print_stats(self, console):
        """Wyświetl statystyki bazy referencyjnej."""
        from rich.table import Table
        from rich import box

        if not self.embeddings:
            console.print("  [red]Baza pusta[/]")
            return

        table = Table(box=box.SIMPLE, show_header=True, header_style="bold cyan")
        table.add_column("Typ", style="dim")
        table.add_column("Znaki", style="white")
        table.add_column("Liczba", style="bold")

        uppercase = [c for c in self.embeddings if c.isupper()]
        lowercase = [c for c in self.embeddings if c.islower()]
        digits = [c for c in self.embeddings if c.isdigit()]
        special = [c for c in self.embeddings if not c.isalnum()]

        table.add_row("Wielkie litery", "".join(sorted(uppercase)), str(len(uppercase)))
        table.add_row("Małe litery", "".join(sorted(lowercase)), str(len(lowercase)))
        table.add_row("Cyfry", "".join(sorted(digits)), str(len(digits)))
        table.add_row("Specjalne", "".join(sorted(special)), str(len(special)))
        table.add_row("ŁĄCZNIE", "", str(len(self.embeddings)))

        console.print(table)
