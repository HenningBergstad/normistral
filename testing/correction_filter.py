"""
correction_filter.py — Levenshtein filter for spell-check overcorrections.
Rejects drastic changes (synonym swaps) while accepting genuine spelling fixes.
Also protects numbers and proper nouns when a protected_words set is provided.

Place in: API/post_edit/correction_filter.py
"""

import difflib
from typing import List, Set, Tuple


def levenshtein_distance(s1: str, s2: str) -> int:
    if len(s1) < len(s2):
        return levenshtein_distance(s2, s1)
    if len(s2) == 0:
        return len(s1)
    previous_row = list(range(len(s2) + 1))
    for i, c1 in enumerate(s1):
        current_row = [i + 1]
        for j, c2 in enumerate(s2):
            current_row.append(min(
                previous_row[j + 1] + 1,
                current_row[j] + 1,
                previous_row[j] + (c1 != c2),
            ))
        previous_row = current_row
    return previous_row[-1]


def filter_corrections(
    original: str,
    corrected: str,
    protected_words: Set[str] = None,
    min_distance: int = 3,
    max_ratio: float = 0.4,
) -> Tuple[str, List[dict]]:
    """
    Compare original and corrected text word-by-word.

    1. Protected words (numbers, proper nouns): any change touching a
       protected word is rejected, keeping the original.
    2. Levenshtein filter: remaining changes are rejected if
       distance >= min_distance AND distance/length > max_ratio.
    3. Word insertions and deletions are always rejected.

    Returns (filtered_text, change_log).
    """
    if not corrected or not corrected.strip():
        return original, [{"action": "reject_all", "reason": "empty output"}]

    if len(corrected.strip()) < len(original.strip()) * 0.5:
        return original, [{"action": "reject_all", "reason": "output too short"}]

    orig_words = original.split()
    corr_words = corrected.split()

    if orig_words == corr_words:
        return original, []

    matcher = difflib.SequenceMatcher(None, orig_words, corr_words)
    result_words: List[str] = []
    change_log: List[dict] = []

    for op, i1, i2, j1, j2 in matcher.get_opcodes():
        if op == "equal":
            result_words.extend(orig_words[i1:i2])

        elif op == "delete":
            result_words.extend(orig_words[i1:i2])
            change_log.append({
                "action": "reject", "type": "deletion",
                "original": " ".join(orig_words[i1:i2]),
                "corrected": "(deleted)",
                "reason": "spell-checker should not delete words",
            })

        elif op == "insert":
            change_log.append({
                "action": "reject", "type": "insertion",
                "original": "(none)",
                "corrected": " ".join(corr_words[j1:j2]),
                "reason": "spell-checker should not insert new words",
            })

        elif op == "replace":
            orig_chunk = " ".join(orig_words[i1:i2])
            corr_chunk = " ".join(corr_words[j1:j2])

            # Check if any original word in this group is protected
            if protected_words:
                orig_stripped = [
                    w.rstrip(".,;:!?\"'()") for w in orig_words[i1:i2]
                ]
                if any(w in protected_words for w in orig_stripped):
                    result_words.extend(orig_words[i1:i2])
                    change_log.append({
                        "action": "reject", "type": "protected",
                        "original": orig_chunk, "corrected": corr_chunk,
                        "reason": "contains protected word (number or proper noun)",
                    })
                    continue

            # Levenshtein distance check
            dist = levenshtein_distance(orig_chunk, corr_chunk)
            max_len = max(len(orig_chunk), len(corr_chunk))
            ratio = dist / max_len if max_len > 0 else 0

            if dist >= min_distance and ratio > max_ratio:
                result_words.extend(orig_words[i1:i2])
                change_log.append({
                    "action": "reject", "type": "overcorrection",
                    "original": orig_chunk, "corrected": corr_chunk,
                    "distance": dist, "ratio": round(ratio, 3),
                    "reason": f"dist {dist} >= {min_distance} and ratio {ratio:.3f} > {max_ratio}",
                })
            else:
                result_words.extend(corr_words[j1:j2])
                change_log.append({
                    "action": "accept", "type": "correction",
                    "original": orig_chunk, "corrected": corr_chunk,
                    "distance": dist, "ratio": round(ratio, 3),
                })

    return " ".join(result_words), change_log
