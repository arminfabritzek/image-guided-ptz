"""Messages, reports and the web page are in English."""

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GERMAN = re.compile(
    r"[äöüÄÖÜß„]|\b(?:nicht|keine?|oder|und|der|die|das|wird|wurde|bitte|beendet|Kamera|Karte|Orte?|Bild|Stufen?|"
    r"Rundgang|Fehler|Warnung|WARNUNG|Ergebnis|Hinweise?|Abschnitt|gemessen|gesperrt|unbekannt|Übersicht|Treffer|TREFFER|daneben)\b")
ALLOWED = {"ä", "ö", "ü", "ß", "Ä", "Ö", "Ü",  # place names become file names
           'File-safe id of a place name ("Tür Süd" -> "tuer-sued").'}


def test_no_german_text_in_the_package():
    found = []
    for path in [*(ROOT / "src").rglob("*.py"), *(ROOT / "examples").glob("*.py")]:
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value not in ALLOWED:
                found += [f"{path.name}:{node.lineno}: {line.strip()[:120]}" for line in node.value.splitlines()
                          if GERMAN.search(line)]
    assert not found, "\n".join(found)
