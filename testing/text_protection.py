"""
text_protection.py — Identify words that should be protected from spell-checking.

Numbers and known proper nouns are identified but NOT masked. The model sees
the full original text (preserving context). After the model responds, the
correction filter reverts any changes to protected words.

Proper noun detection uses Apertium's morphological analyzer + CG
disambiguator. Only words tagged <np> after disambiguation are protected.

Place in: API/post_edit/text_protection.py
"""

import re
import subprocess
from typing import Set

AUTOMORF_BIN = "/Users/henningbergstad/apertium/apertium-nob/nob.automorf.bin"
RLX_BIN = "/Users/henningbergstad/apertium/apertium-nob/nob.rlx.bin"


def identify_protected_words(text: str) -> Set[str]:
    """
    Identify words that should not be modified by the spell checker.
    Returns a set of surface forms (stripped of trailing punctuation).

    Protected words:
    - Numbers: any word containing a digit (e.g., '1812', '1700-tallet')
    - Known proper nouns: words tagged <np> by Apertium after disambiguation
    """
    protected = set()

    # Numbers
    for word in text.split():
        stripped = word.rstrip(".,;:!?\"'()")
        if re.search(r'\d', stripped):
            protected.add(stripped)

    # Proper nouns
    protected.update(_get_known_proper_nouns(text))

    return protected


def _get_known_proper_nouns(text: str) -> Set[str]:
    """
    Run Apertium's morphological analyzer + CG disambiguator and return
    surface forms of words tagged as proper nouns (<np>).

    Uses disambiguation to avoid false positives — words like "av" that
    CAN be <np> in theory but are <pr> in context are correctly excluded.
    """
    try:
        proc_morph = subprocess.run(
            ["lt-proc", "-w", AUTOMORF_BIN],
            input=text, capture_output=True, text=True, timeout=5,
        )
        proc_disam = subprocess.run(
            ["cg-proc", RLX_BIN],
            input=proc_morph.stdout, capture_output=True, text=True, timeout=5,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired) as e:
        print(f"Apertium lt-proc/cg-proc unavailable: {e}")
        return set()

    proper_nouns = set()
    for match in re.finditer(r'\^([^/\$]+)/([^\$]+)\$', proc_disam.stdout):
        surface = match.group(1)
        analyses = match.group(2)

        if not analyses.startswith('*') and '<np>' in analyses:
            proper_nouns.add(surface)

    return proper_nouns
