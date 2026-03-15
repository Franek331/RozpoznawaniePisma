"""
utils.py — Funkcje pomocnicze: szukanie obrazów, zapis wyników, banner.
"""

import json
from pathlib import Path
from typing import List
from datetime import datetime

from rich.console import Console
from rich.text import Text


SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}


def find_images(path: Path) -> List[Path]:
    """Znajdź wszystkie obsługiwane obrazy w pliku lub folderze."""
    if path.is_file():
        if path.suffix.lower() in SUPPORTED_EXTENSIONS:
            return [path]
        return []

    images = []
    for ext in SUPPORTED_EXTENSIONS:
        images.extend(path.glob(f"*{ext}"))
        images.extend(path.glob(f"*{ext.upper()}"))

    return sorted(set(images))


def save_results(results: list, output_path: str, console: Console):
    """Zapisz wyniki do pliku .txt lub .json (na podstawie rozszerzenia)."""
    out = Path(output_path)

    try:
        if out.suffix.lower() == ".json":
            with open(out, "w", encoding="utf-8") as f:
                json.dump({
                    "timestamp": datetime.now().isoformat(),
                    "total": len(results),
                    "results": results
                }, f, ensure_ascii=False, indent=2)
        else:
            with open(out, "w", encoding="utf-8") as f:
                f.write(f"HandwritingOCR — Wyniki rozpoznawania\n")
                f.write(f"Data: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write("=" * 60 + "\n\n")
                for r in results:
                    f.write(f"Plik: {r['filename']}\n")
                    f.write(f"Język: {r.get('language', 'unknown')}\n")
                    f.write(f"Pewność: {r.get('confidence', 0)*100:.1f}%\n")
                    f.write(f"Czas: {r.get('processing_time', 0):.2f}s\n")
                    if r.get("error"):
                        f.write(f"BŁĄD: {r['error']}\n")
                    else:
                        f.write(f"\nTekst:\n{r.get('text', '')}\n")
                    f.write("\n" + "-" * 60 + "\n\n")

        console.print(f"\n[bold green]✓ Wyniki zapisano do:[/] {out.resolve()}")

    except Exception as e:
        console.print(f"\n[red]❌ Błąd zapisu:[/] {e}")


def print_banner(console: Console):
    """Wyświetl banner startowy."""
    banner = Text()
    banner.append("\n  ╔══════════════════════════════════════════════╗\n", style="blue")
    banner.append("  ║     ", style="blue")
    banner.append("HandwritingOCR", style="bold white")
    banner.append("  v1.0  |  TrOCR Engine   ", style="dim")
    banner.append("║\n", style="blue")
    banner.append("  ║  ", style="blue")
    banner.append("🇵🇱 Polski  🇬🇧 English  🇩🇪 Deutsch", style="cyan")
    banner.append("         ║\n", style="blue")
    banner.append("  ╚══════════════════════════════════════════════╝\n", style="blue")
    console.print(banner)
