"""
recognizer.py — Wrapper na model TrOCR z opcjonalną personalizacją
               przez bazę referencyjną pisma (CharacterReference).
"""

import torch
import math
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from PIL import Image
from typing import Tuple, Optional

from character_reference import CharacterReference


MODEL_MAP = {
    "base": "microsoft/trocr-base-handwritten",
    "large": "microsoft/trocr-large-handwritten",
}


class HandwritingRecognizer:
    """Rozpoznawanie pisma ręcznego TrOCR + opcjonalna referencja znakowa."""

    def __init__(self, model_size: str = "large", console=None):
        self.model_name = MODEL_MAP.get(model_size, MODEL_MAP["large"])
        self.console = console
        self.character_ref: Optional[CharacterReference] = None
        self._load_model()

    def _load_model(self):
        if self.console:
            self.console.print(f"  [dim]Model:[/] {self.model_name}")

        if torch.cuda.is_available():
            self.device = torch.device("cuda")
            device_name = f"CUDA ({torch.cuda.get_device_name(0)})"
        elif torch.backends.mps.is_available():
            self.device = torch.device("mps")
            device_name = "Apple MPS"
        else:
            self.device = torch.device("cpu")
            device_name = "CPU"

        if self.console:
            self.console.print(f"  [dim]Urządzenie:[/] {device_name}")

        self.processor = TrOCRProcessor.from_pretrained(self.model_name)
        self.model = VisionEncoderDecoderModel.from_pretrained(self.model_name)
        self.model = self.model.to(self.device)
        self.model.eval()

    def load_character_reference(
        self,
        config_path,
        char_order: Optional[str] = None,
        cache_path=None
    ) -> dict:
        """
        Załaduj bazę referencyjną pisma z config.png.
        Musi być wywołane PO _load_model() — używa tego samego procesora i encodera.
        """
        self.character_ref = CharacterReference(
            processor=self.processor,
            model=self.model,
            device=self.device,
            console=self.console
        )
        return self.character_ref.build_from_image(
            config_path=config_path,
            char_order=char_order,
            cache_path=cache_path
        )

    @torch.no_grad()
    def recognize(self, image: Image.Image) -> Tuple[str, float]:
        """
        Rozpoznaj tekst. Jeśli confidence niska i załadowano referencję,
        wynik jest korygowany przez dopasowanie znaków z bazy.
        """
        pixel_values = self.processor(
            images=image,
            return_tensors="pt"
        ).pixel_values.to(self.device)

        outputs = self.model.generate(
            pixel_values,
            num_beams=5,
            max_new_tokens=128,
            output_scores=True,
            return_dict_in_generate=True,
        )

        text = self.processor.batch_decode(
            outputs.sequences, skip_special_tokens=True
        )[0].strip()

        confidence = self._compute_confidence(outputs)

        # Korekcja przez referencję pisma (gdy confidence niska)
        if self.character_ref and self.character_ref.is_loaded:
            text, confidence = self.character_ref.correct_text(
                original_text=text,
                input_image=image,
                trocr_confidence=confidence
            )

        return text, confidence

    def _compute_confidence(self, outputs) -> float:
        try:
            scores = outputs.scores
            if not scores:
                return 0.5
            log_probs = []
            for score in scores:
                probs = torch.softmax(score, dim=-1)
                max_prob = probs.max(dim=-1).values.item()
                if max_prob > 0:
                    log_probs.append(math.log(max_prob))
            if not log_probs:
                return 0.5
            return round(min(max(math.exp(sum(log_probs) / len(log_probs)), 0.0), 1.0), 4)
        except Exception:
            return 0.5