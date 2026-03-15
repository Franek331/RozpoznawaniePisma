"""
postprocessor.py — Postprocessing rozpoznanego tekstu.

Funkcje:
  1. Detekcja języka (langdetect + heurystyki)
  2. Korekta ortograficzna (pyspellchecker) dla PL/EN/DE
  3. Normalizacja znaków (polskie ogonki, umlauty)
  4. Usunięcie artefaktów OCR (powtórzenia, losowe znaki)
"""

import re
import unicodedata
from typing import Optional, Tuple

try:
    from langdetect import detect, DetectorFactory
    DetectorFactory.seed = 42   # powtarzalność wyników
    LANGDETECT_AVAILABLE = True
except ImportError:
    LANGDETECT_AVAILABLE = False

try:
    from spellchecker import SpellChecker
    SPELLCHECK_AVAILABLE = True
except ImportError:
    SPELLCHECK_AVAILABLE = False


# Słowniki heurystyczne — typowe słowa dla każdego języka
LANG_HINTS = {
    "pl": {
        "words": {"i", "w", "z", "na", "do", "się", "nie", "to", "jest",
                  "jak", "że", "ale", "już", "być", "ma", "jej", "jego",
                  "przez", "jestem", "czy", "po", "co", "tak"},
        "chars": set("ąćęłńóśźżĄĆĘŁŃÓŚŹŻ")
    },
    "de": {
        "words": {"und", "der", "die", "das", "ist", "ich", "ein", "eine",
                  "mit", "von", "auf", "für", "nicht", "sich", "sie",
                  "haben", "werden", "sind", "dem", "den", "des"},
        "chars": set("äöüÄÖÜß")
    },
    "en": {
        "words": {"the", "and", "is", "in", "it", "of", "to", "a", "that",
                  "was", "for", "on", "are", "with", "as", "at", "be",
                  "this", "have", "from", "or", "an", "but", "not"},
        "chars": set()
    }
}

# Mapa naprawcza najczęstszych błędów OCR dla pisma ręcznego
OCR_FIXES = {
    # Cyfry mylone z literami
    r'\b0\b': 'O',           # 0 jako litera w kontekście słów
    r'(?<=[a-zA-Z])1(?=[a-zA-Z])': 'l',   # 1 → l między literami
    # Typowe błędy ViT
    r'\s{2,}': ' ',          # podwójne spacje
    r'[^\x00-\x7F\u00C0-\u024F]+': '',   # znaki spoza Latin Extended-B
}


class TextPostprocessor:
    """Postprocesing tekstu: detekcja języka + korekta + normalizacja."""

    def __init__(self):
        self._spell_cache = {}   # cache SpellChecker per język

    # ------------------------------------------------------------------ #
    #  PUBLICZNE API                                                        #
    # ------------------------------------------------------------------ #

    def process(
        self,
        text: str,
        lang_hint: Optional[str] = None
    ) -> Tuple[str, str]:
        """
        Pełny postprocessing.

        Parametry:
            text:      surowy tekst z TrOCR
            lang_hint: sugerowany język ('pl'/'en'/'de') lub None (auto)

        Zwraca:
            (przetworzony_tekst, kod_języka)
        """
        if not text.strip():
            return text, "unknown"

        # 1. Napraw typowe artefakty OCR
        text = self._fix_ocr_artifacts(text)

        # 2. Normalizacja Unicode (NFC)
        text = unicodedata.normalize("NFC", text)

        # 3. Detekcja języka
        lang = lang_hint if lang_hint else self.detect_language(text)

        # 4. Korekta ortograficzna
        if SPELLCHECK_AVAILABLE and lang in ("pl", "en", "de"):
            text = self._spellcheck(text, lang)

        # 5. Finalne czyszczenie
        text = self._final_cleanup(text)

        return text, lang

    def detect_language(self, text: str) -> str:
        """
        Wykryj język tekstu — kombinacja langdetect + heurystyk znakowych.
        Zwraca kod ISO 639-1: 'pl', 'en', 'de', lub 'unknown'.
        """
        if not text.strip() or len(text) < 5:
            return "unknown"

        text_lower = text.lower()
        words = set(re.findall(r'\b\w+\b', text_lower))

        # Heurystyki znakowe (najwyższy priorytet — jednoznaczne)
        chars_in_text = set(text)
        pl_chars = LANG_HINTS["pl"]["chars"] & chars_in_text
        de_chars = LANG_HINTS["de"]["chars"] & chars_in_text

        if pl_chars and not de_chars:
            return "pl"
        if de_chars and not pl_chars:
            return "de"

        # Heurystyki słownikowe — policz trafienia
        scores = {}
        for lang, hints in LANG_HINTS.items():
            score = len(words & hints["words"])
            # Bonus za znaki specyficzne
            score += len(set(text) & hints["chars"]) * 2
            scores[lang] = score

        if any(v > 0 for v in scores.values()):
            best = max(scores, key=scores.get)
            if scores[best] > 0:
                return best

        # Fallback: langdetect
        if LANGDETECT_AVAILABLE:
            try:
                detected = detect(text)
                if detected in ("pl", "en", "de"):
                    return detected
                # Mapowanie bliskoznacznych języków
                if detected in ("af", "nl"):
                    return "de"
                return "en"   # domyślnie angielski dla łacinki
            except Exception:
                pass

        return "unknown"

    # ------------------------------------------------------------------ #
    #  PRYWATNE METODY                                                      #
    # ------------------------------------------------------------------ #

    def _fix_ocr_artifacts(self, text: str) -> str:
        """Napraw typowe błędy OCR pisma ręcznego."""
        # Usuń znaki kontrolne (poza newline/tab)
        text = re.sub(r'[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]', '', text)
        # Znormalizuj różne rodzaje apostrofów/cudzysłowów
        text = re.sub(r'[`´''‛]', "'", text)
        text = re.sub(r'[„"‟""«»]', '"', text)
        # Usuń wielokrotne powtórzenia tego samego znaku niealfanumerycznego
        text = re.sub(r'([^\w\s])\1{3,}', r'\1', text)
        # Napraw spacje
        text = re.sub(r' +', ' ', text)
        text = re.sub(r'\n{3,}', '\n\n', text)
        return text.strip()

    def _get_spellchecker(self, lang: str) -> Optional[object]:
        """Zwróć (z cache) SpellChecker dla danego języka."""
        if not SPELLCHECK_AVAILABLE:
            return None
        if lang not in self._spell_cache:
            try:
                lang_map = {"pl": "pl", "en": "en", "de": "de"}
                self._spell_cache[lang] = SpellChecker(language=lang_map[lang])
            except Exception:
                self._spell_cache[lang] = None
        return self._spell_cache.get(lang)

    def _spellcheck(self, text: str, lang: str) -> str:
        """
        Korekta ortograficzna z pyspellchecker.
        Poprawia tylko słowa z dużą pewnością (jedno możliwe poprawienie).
        """
        spell = self._get_spellchecker(lang)
        if spell is None:
            return text

        words = text.split()
        corrected = []

        for word in words:
            # Zachowaj interpunkcję
            prefix = re.match(r'^([^\w]*)', word).group(1)
            suffix = re.search(r'([^\w]*)$', word).group(1)
            core = word[len(prefix):len(word)-len(suffix)] if suffix else word[len(prefix):]

            if not core or len(core) < 3:
                corrected.append(word)
                continue

            # Sprawdź tylko jeśli słowo zawiera małe litery (nie akronimy)
            if core.isupper():
                corrected.append(word)
                continue

            candidates = spell.candidates(core.lower())
            if candidates and len(candidates) == 1:
                correction = list(candidates)[0]
                # Zachowaj wielkość liter oryginału
                if core[0].isupper():
                    correction = correction.capitalize()
                corrected.append(prefix + correction + suffix)
            else:
                corrected.append(word)

        return ' '.join(corrected)

    def _final_cleanup(self, text: str) -> str:
        """Końcowe czyszczenie i formatowanie."""
        # Pierwsza litera zdania wielka
        sentences = re.split(r'([.!?]\s+)', text)
        result = []
        for part in sentences:
            if part and not re.match(r'[.!?]\s+', part):
                part = part[0].upper() + part[1:] if len(part) > 1 else part.upper()
            result.append(part)
        text = ''.join(result)

        # Spacja po przecinku/kropce jeśli brakuje
        text = re.sub(r'([,;:])(?=[^\s])', r'\1 ', text)

        return text.strip()
