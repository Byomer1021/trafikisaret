"""Testler icin gecici klasor - sistem %TEMP%'i kullanmadan.

Bu makinede %TEMP% altina yazmak tekrar tekrar izin hatasi veriyor: pip
derleme yalitimi iki ayri projede WinError 5 aldi, ve test_split.py da ayni
yerde `PermissionError` ile duzensiz sekilde patladi. Hata gercek bir kusuru
degil ortami gosteriyor, ama duzensiz patlayan bir test guvenilmez hale gelir
ve insan onu ciddiye almayi birakir - en kotu test budur.

Bu yuzden gecici veri depo icinde, .gitignore'lu bir klasorde uretiliyor.
"""

from __future__ import annotations

import shutil
import uuid
from contextlib import contextmanager
from collections.abc import Iterator
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

#: .gitignore bu adi disliyor.
BASE = ROOT / ".test_tmp"


@contextmanager
def temp_dir() -> Iterator[Path]:
    """Kullan-at klasor uretir ve cikista temizler."""
    path = BASE / uuid.uuid4().hex[:12]
    path.mkdir(parents=True, exist_ok=True)
    try:
        yield path
    finally:
        # Windows'ta acik kalan bir tanitici silmeyi engelleyebiliyor; testin
        # kendisi bu yuzden basarisiz sayilmamali.
        shutil.rmtree(path, ignore_errors=True)
        if BASE.is_dir() and not any(BASE.iterdir()):
            BASE.rmdir()
