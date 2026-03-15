#!/usr/bin/env python3
"""
=============================================================
  HandwritingOCR — TrOCR + OpenCV | PL / EN / DE
  Autor: twój projekt
  Opis: Rozpoznawanie pisma ręcznego z zaawansowanym
        preprocessingiem i detekcją języka.
=============================================================
"""

import argparse
import sys
import time
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TimeElapsedColumn
from rich.text import Text
from rich import box

from recognizer import HandwritingRecognizer
from preprocessor import ImagePreprocessor
from postprocessor import TextPostprocessor
from utils import find_images, print_banner, save_results

console = Console()

SUPPORTED_LANGS = {"pl": "Polski", "en": "English", "de": "Deutsch"}


def parse_args():
    parser = argparse.ArgumentParser(
        description="HandwritingOCR — rozpoznawanie pisma ręcznego (PL/EN/DE)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Przykłady użycia:
  python main.py obraz.jpg
  python main.py folder_ze_zdjęciami/
  python main.py obraz.png --lang pl --verbose
  python main.py folder/ --save wyniki.txt --model large
        """
    )
    parser.add_argument("input", help="Ścieżka do obrazu lub folderu z obrazami")
    parser.add_argument(
        "--lang", "-l",
        choices=["pl", "en", "de", "auto"],
        default="auto",
        help="Język tekstu (domyślnie: auto-detekcja)"
    )
    parser.add_argument(
        "--model", "-m",
        choices=["base", "large"],
        default="large",
        help="Rozmiar modelu TrOCR (large = dokładniejszy, wolniejszy)"
    )
    parser.add_argument(
        "--save", "-s",
        metavar="PLIK",
        help="Zapisz wyniki do pliku tekstowego"
    )
    parser.add_argument(
        "--no-preprocess",
        action="store_true",
        help="Pomiń preprocessing obrazu"
    )
    parser.add_argument(
        "--no-spellcheck",
        action="store_true",
        help="Pomiń korektę ortograficzną"
    )
    parser.add_argument(
        "--segment-lines",
        action="store_true",
        help="Segmentuj obraz na linie (dla dokumentów wieloliniowych)"
    )
    parser.add_argument(
        "--confidence",
        action="store_true",
        help="Pokaż wynik pewności (confidence score) dla każdego fragmentu"
    )
    parser.add_argument(
        "--config",
        metavar="config.png",
        help="Obraz z odręcznym alfabetem osoby — personalizacja OCR"
    )
    parser.add_argument(
        "--config-chars",
        metavar='"AaBbCc..."',
        help="Kolejność znaków w --config (domyślnie: A-Z a-z 0-9 PL DE)"
    )
    parser.add_argument(
        "--config-cache",
        metavar="PLIK.pkl",
        default="handwriting_ref.pkl",
        help="Plik cache embeddingi referencji (domyślnie: handwriting_ref.pkl)"
    )
    parser.add_argument(
        "--config-stats",
        action="store_true",
        help="Wyświetl statystyki wczytanej bazy referencyjnej"
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Tryb szczegółowy — wyświetl szczegóły preprocessingu"
    )
    parser.add_argument(
        "--save-preprocessed",
        metavar="FOLDER",
        help="Zapisz przetworzone obrazy do folderu (do debugowania)"
    )
    return parser.parse_args()


def process_single_image(
    image_path: Path,
    recognizer: HandwritingRecognizer,
    preprocessor: ImagePreprocessor,
    postprocessor: TextPostprocessor,
    args,
    console: Console
) -> dict:
    """Przetwórz pojedynczy obraz i zwróć wyniki."""
    result = {
        "path": str(image_path),
        "filename": image_path.name,
        "text": "",
        "language": "unknown",
        "confidence": 0.0,
        "lines": [],
        "processing_time": 0.0,
        "error": None
    }

    t_start = time.time()

    try:
        # 1. Preprocessing
        if not args.no_preprocess:
            if args.verbose:
                console.print(f"  [cyan]→ Preprocessing:[/] {image_path.name}")
            processed_images, preprocess_info = preprocessor.process(
                image_path,
                segment_lines=args.segment_lines,
                save_debug=args.save_preprocessed,
                verbose=args.verbose
            )
            if args.verbose:
                for key, val in preprocess_info.items():
                    console.print(f"    [dim]{key}:[/] {val}")
        else:
            processed_images = [preprocessor.load_only(image_path)]
            preprocess_info = {"preprocessing": "pominięto"}

        # 2. Rozpoznawanie
        all_lines = []
        total_confidence = 0.0

        for idx, img in enumerate(processed_images):
            text, confidence = recognizer.recognize(img)
            all_lines.append({"line": idx + 1, "text": text, "confidence": confidence})
            total_confidence += confidence

        full_text = " ".join(line["text"] for line in all_lines)
        avg_confidence = total_confidence / len(all_lines) if all_lines else 0.0

        # 3. Postprocessing
        if not args.no_spellcheck and full_text.strip():
            lang_hint = None if args.lang == "auto" else args.lang
            full_text, detected_lang = postprocessor.process(full_text, lang_hint=lang_hint)
        else:
            detected_lang = postprocessor.detect_language(full_text) if full_text.strip() else "unknown"

        result.update({
            "text": full_text,
            "language": detected_lang,
            "confidence": round(avg_confidence, 4),
            "lines": all_lines,
            "processing_time": round(time.time() - t_start, 2)
        })

    except Exception as e:
        result["error"] = str(e)
        result["processing_time"] = round(time.time() - t_start, 2)
        if args.verbose:
            import traceback
            console.print_exception()

    return result


def display_result(result: dict, args, console: Console):
    """Wyświetl wynik rozpoznawania w konsoli."""
    filename = result["filename"]
    lang_code = result["language"]
    lang_name = SUPPORTED_LANGS.get(lang_code, lang_code)

    if result["error"]:
        console.print(Panel(
            f"[red]❌ Błąd:[/] {result['error']}",
            title=f"[bold red]{filename}[/]",
            border_style="red"
        ))
        return

    # Nagłówek
    header = Text()
    header.append(f"📄 {filename}", style="bold white")
    header.append(f"  |  🌍 {lang_name}", style="cyan")
    header.append(f"  |  ⏱ {result['processing_time']}s", style="dim")
    if args.confidence:
        conf_pct = result['confidence'] * 100
        color = "green" if conf_pct > 70 else "yellow" if conf_pct > 40 else "red"
        header.append(f"  |  🎯 {conf_pct:.1f}%", style=color)

    console.print(Panel(
        f"[white]{result['text']}[/]" if result["text"].strip() else "[dim italic]— brak tekstu —[/]",
        title=header,
        border_style="blue",
        padding=(1, 2)
    ))

    # Szczegóły linii (verbose + segment_lines)
    if args.verbose and args.segment_lines and len(result["lines"]) > 1:
        table = Table(box=box.SIMPLE, show_header=True, header_style="bold cyan")
        table.add_column("Linia", style="dim", width=6)
        table.add_column("Tekst", style="white")
        if args.confidence:
            table.add_column("Pewność", style="green", width=10)

        for line_data in result["lines"]:
            row = [str(line_data["line"]), line_data["text"]]
            if args.confidence:
                pct = f"{line_data['confidence']*100:.1f}%"
                row.append(pct)
            table.add_row(*row)

        console.print(table)


def main():
    print_banner(console)

    args = parse_args()
    input_path = Path(args.input)

    if not input_path.exists():
        console.print(f"[red]❌ Nie znaleziono:[/] {input_path}")
        sys.exit(1)

    # Znajdź obrazy
    images = find_images(input_path)
    if not images:
        console.print(f"[red]❌ Brak obsługiwanych obrazów w:[/] {input_path}")
        sys.exit(1)

    console.print(f"\n[bold green]✓[/] Znaleziono [bold]{len(images)}[/] obraz(ów)\n")

    # Inicjalizacja komponentów
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        transient=True,
        console=console
    ) as progress:
        task = progress.add_task("⏳ Ładowanie modelu TrOCR...", total=None)
        recognizer = HandwritingRecognizer(model_size=args.model, console=console)
        progress.update(task, description="✅ Model załadowany")

    # Załaduj referencję pisma (jeśli podano --config)
    if args.config:
        config_path = Path(args.config)
        if not config_path.exists():
            console.print(f"[red]❌ Nie znaleziono config:[/] {config_path}")
            sys.exit(1)

        console.print("\n[bold cyan]🖊  Personalizacja OCR — ładowanie próbki pisma...[/]")
        cache_path = Path(args.config_cache) if args.config_cache else None

        with Progress(SpinnerColumn(), TextColumn("[progress.description]{task.description}"),
                      transient=True, console=console) as prog:
            t = prog.add_task("⏳ Analiza alfabetu...", total=None)
            ref_info = recognizer.load_character_reference(
                config_path=config_path,
                char_order=args.config_chars if args.config_chars else None,
                cache_path=cache_path
            )
            prog.update(t, description="✅ Baza referencji gotowa")

        n_chars = ref_info.get("w_bazie", "?")
        console.print(f"[green]✓[/] Referencja załadowana: [bold]{n_chars}[/] znaków")
        if args.verbose:
            for k, v in ref_info.items():
                console.print(f"  [dim]{k}:[/] {v}")
        if args.config_stats and recognizer.character_ref:
            recognizer.character_ref.print_stats(console)

    preprocessor = ImagePreprocessor()
    postprocessor = TextPostprocessor()

    console.print()

    # Przetwarzanie
    all_results = []

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
        TimeElapsedColumn(),
        console=console
    ) as progress:
        task = progress.add_task("🔍 Rozpoznawanie...", total=len(images))

        for image_path in images:
            progress.update(task, description=f"🔍 {image_path.name[:40]}")
            result = process_single_image(
                image_path, recognizer, preprocessor, postprocessor, args, console
            )
            all_results.append(result)
            progress.advance(task)

    console.print()

    # Wyniki
    console.rule("[bold blue]WYNIKI ROZPOZNAWANIA[/]")
    console.print()

    for result in all_results:
        display_result(result, args, console)

    # Podsumowanie
    successful = [r for r in all_results if not r["error"]]
    failed = [r for r in all_results if r["error"]]
    avg_time = sum(r["processing_time"] for r in all_results) / len(all_results)

    console.print()
    console.rule("[bold]PODSUMOWANIE[/]")

    summary = Table(box=box.SIMPLE, show_header=False)
    summary.add_column("", style="dim")
    summary.add_column("", style="bold")
    summary.add_row("✅ Sukces:", str(len(successful)))
    summary.add_row("❌ Błędy:", str(len(failed)))
    summary.add_row("⏱ Śr. czas:", f"{avg_time:.2f}s / obraz")
    if successful:
        avg_conf = sum(r["confidence"] for r in successful) / len(successful)
        summary.add_row("🎯 Śr. pewność:", f"{avg_conf*100:.1f}%")

    console.print(summary)

    # Zapis wyników
    if args.save:
        save_results(all_results, args.save, console)


if __name__ == "__main__":
    main()