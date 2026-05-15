#!/usr/bin/env python3
"""
generate_test_set.py — Generate test set for normistral-spell model testing.

Pulls clean bokmål sentences from Norwegian Wikipedia, then uses ErrorInjector
from generate_spell_errors.py to create test pairs with known ground truth.

Usage:
    python generate_test_set.py                      # default output: test_set.json
    python generate_test_set.py -o my_tests.json     # custom output path
    python generate_test_set.py --seed 99999          # different seed

Requires: generate_spell_errors.py in the same directory.
"""

import argparse
import json
import random
import re
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "training"))


from generate_spell_errors import (
    ErrorInjector,
    COMPOUND_MERGES,
    COMPOUND_SPLITS,
    MIN_CHAR_ERROR_WORD_LEN,
    load_sentences,
)

# Different seed from training (42) to avoid overlap
DEFAULT_SEED = 12345

# Test counts
N_PER_ERROR_TYPE = 30
N_CLEAN = 60
N_FILTER = 60


# ─── Character-level error tests ───────────────────────────

def generate_char_error_tests(injector, fn_name, sentences, n, seed):
    """Generate n test pairs for a specific character-level error type."""
    random.seed(seed + hash(fn_name) % 10000)
    error_fn = getattr(injector, fn_name)
    tests = []
    used = set()

    shuffled = list(sentences)
    random.shuffle(shuffled)

    for sentence in shuffled:
        if len(tests) >= n:
            break
        if sentence in used:
            continue

        words = sentence.split()
        indices = list(range(len(words)))
        random.shuffle(indices)

        for idx in indices:
            word = words[idx]
            stripped = word.rstrip(".,;:!?\"'()")
            punct = word[len(stripped):]
            if len(stripped) < MIN_CHAR_ERROR_WORD_LEN:
                continue
            corrupted, ok = error_fn(stripped)
            if ok and corrupted != stripped:
                new_words = list(words)
                new_words[idx] = corrupted + punct
                tests.append({
                    "clean": sentence,
                    "corrupted": " ".join(new_words),
                })
                used.add(sentence)
                break

    return tests[:n]


# ─── og/å confusion tests ──────────────────────────────────

def generate_og_aa_tests(sentences, n, seed):
    """Generate og/å swap test pairs."""
    random.seed(seed + 9999)
    tests = []
    used = set()
    shuffled = list(sentences)
    random.shuffle(shuffled)

    for sentence in shuffled:
        if len(tests) >= n:
            break
        if sentence in used:
            continue

        # å → og (wrong: conjunction replacing infinitive marker)
        m = re.search(r'\bå\b', sentence)
        if m:
            pos = m.start()
            repl = "Og" if pos == 0 else "og"
            corrupted = sentence[:pos] + repl + sentence[pos + 1:]
            if corrupted != sentence:
                tests.append({"clean": sentence, "corrupted": corrupted})
                used.add(sentence)
                continue

        # og → å (wrong: infinitive marker replacing conjunction)
        m = re.search(r'\bog\b', sentence)
        if m:
            pos = m.start()
            repl = "Å" if pos == 0 else "å"
            corrupted = sentence[:pos] + repl + sentence[pos + 2:]
            if corrupted != sentence:
                tests.append({"clean": sentence, "corrupted": corrupted})
                used.add(sentence)

    return tests[:n]


# ─── Compound merge tests ──────────────────────────────────

def generate_compound_merge_tests(sentences, n, seed):
    """Test: correct 'i dag' exists in sentence → inject wrong 'idag'."""
    random.seed(seed + 8888)
    tests = []
    used = set()
    shuffled = list(sentences)
    random.shuffle(shuffled)

    for sentence in shuffled:
        if len(tests) >= n:
            break
        if sentence in used:
            continue
        lower = sentence.lower()

        for correct, wrong in COMPOUND_MERGES.items():
            idx = lower.find(correct)
            if idx == -1:
                continue
            end = idx + len(correct)
            before_ok = (idx == 0 or not sentence[idx - 1].isalpha())
            after_ok = (end >= len(sentence) or not sentence[end].isalpha())
            if before_ok and after_ok:
                repl = (wrong[0].upper() + wrong[1:]) if sentence[idx].isupper() else wrong
                corrupted = sentence[:idx] + repl + sentence[end:]
                tests.append({"clean": sentence, "corrupted": corrupted})
                used.add(sentence)
                break

    return tests[:n]


# ─── Compound split tests ──────────────────────────────────

def generate_compound_split_tests(sentences, n, seed):
    """Test: correct 'istedenfor' exists → inject wrong 'i stedenfor'."""
    random.seed(seed + 7777)
    tests = []
    used = set()
    shuffled = list(sentences)
    random.shuffle(shuffled)

    for sentence in shuffled:
        if len(tests) >= n:
            break
        if sentence in used:
            continue

        for correct, wrong in COMPOUND_SPLITS.items():
            pat = re.compile(r'\b' + re.escape(correct) + r'\b', re.IGNORECASE)
            m = pat.search(sentence)
            if m:
                orig = m.group()
                repl = (wrong[0].upper() + wrong[1:]) if orig[0].isupper() else wrong
                corrupted = sentence[:m.start()] + repl + sentence[m.end():]
                tests.append({"clean": sentence, "corrupted": corrupted})
                used.add(sentence)
                break

    return tests[:n]


# ─── Clean text preservation tests ──────────────────────────

def generate_clean_tests(sentences, n, seed):
    """Select n clean sentences — model should return them unchanged."""
    random.seed(seed + 6666)
    selected = random.sample(sentences, min(n, len(sentences)))
    return [{"clean": s, "corrupted": s} for s in selected]


# ─── Correction filter tests (offline) ─────────────────────

def generate_filter_tests(sentences, injector, n, seed):
    """
    Generate test triples for the Levenshtein correction filter.
    These test the filter logic, not the model — no Ollama needed.
    """
    random.seed(seed + 5555)
    tests = []
    shuffled = list(sentences)
    random.shuffle(shuffled)
    idx = 0

    # -- Synonym swaps (should be rejected) -- ~20 cases
    swaps = [
        "absolutt", "velkommen", "interessant", "overraskende", "fantastisk",
        "utmerket", "betydelig", "annerledes", "tilsvarende", "opprinnelig",
        "midlertidig", "permanent", "uavhengig", "tilstrekkelig", "nødvendig",
        "omfattende", "vesentlig", "avgjørende", "grunnleggende", "betraktelig",
    ]
    for i in range(20):
        sentence = shuffled[idx]; idx += 1
        words = sentence.split()
        candidates = [j for j, w in enumerate(words) if len(w.rstrip(".,;:!?")) >= 5]
        if not candidates:
            continue
        wi = random.choice(candidates)
        orig_word = words[wi]
        stripped = orig_word.rstrip(".,;:!?")
        punct = orig_word[len(stripped):]
        new_word = swaps[i % len(swaps)]
        if stripped[0].isupper():
            new_word = new_word[0].upper() + new_word[1:]
        mod_words = list(words)
        mod_words[wi] = new_word + punct
        tests.append({
            "description": f"Synonym swap: '{stripped}' → '{new_word}'",
            "type": "reject_overcorrection",
            "original": sentence,
            "model_output": " ".join(mod_words),
            "expected": sentence,
        })

    # -- Small edits (should be accepted) -- ~15 cases
    for i in range(15):
        sentence = shuffled[idx]; idx += 1
        words = sentence.split()
        candidates = [j for j, w in enumerate(words) if len(w.rstrip(".,;:!?")) >= 4]
        if not candidates:
            continue
        wi = random.choice(candidates)
        word = words[wi]
        stripped = word.rstrip(".,;:!?")
        punct = word[len(stripped):]
        corrupted_word, ok = injector._drop_letter(stripped)
        if not ok:
            corrupted_word, ok = injector._duplicate_letter(stripped)
        if ok and corrupted_word != stripped:
            err_words = list(words)
            err_words[wi] = corrupted_word + punct
            tests.append({
                "description": f"Small edit accepted: '{corrupted_word}' → '{stripped}'",
                "type": "accept_correction",
                "original": " ".join(err_words),
                "model_output": sentence,
                "expected": sentence,
            })

    # -- Word deletions (should be rejected) -- ~10 cases
    for i in range(10):
        sentence = shuffled[idx]; idx += 1
        words = sentence.split()
        if len(words) < 4:
            continue
        wi = random.randint(1, len(words) - 2)
        deleted = words[:wi] + words[wi + 1:]
        tests.append({
            "description": f"Word deletion: removed '{words[wi]}'",
            "type": "reject_deletion",
            "original": sentence,
            "model_output": " ".join(deleted),
            "expected": sentence,
        })

    # -- Word insertions (should be rejected) -- ~10 cases
    inserts = ["plutselig", "faktisk", "egentlig", "dessverre", "heldigvis",
               "sannsynligvis", "tilsynelatende", "angivelig", "visstnok", "nødvendigvis"]
    for i in range(10):
        sentence = shuffled[idx]; idx += 1
        words = sentence.split()
        if len(words) < 3:
            continue
        wi = random.randint(1, len(words) - 1)
        inserted = words[:wi] + [inserts[i % len(inserts)]] + words[wi:]
        tests.append({
            "description": f"Word insertion: added '{inserts[i % len(inserts)]}'",
            "type": "reject_insertion",
            "original": sentence,
            "model_output": " ".join(inserted),
            "expected": sentence,
        })

    # -- No changes (should pass through) -- ~5 cases
    for i in range(5):
        sentence = shuffled[idx]; idx += 1
        tests.append({
            "description": "No changes needed",
            "type": "accept_no_change",
            "original": sentence,
            "model_output": sentence,
            "expected": sentence,
        })

    return tests[:n]


# ─── Main ──────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Generate test set for normistral-spell model",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("-o", "--output", default="test_set.json",
                        help="Output JSON file")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED,
                        help="Random seed (use a different seed than training!)")
    parser.add_argument("--max_sentences", type=int, default=50000,
                        help="Max Wikipedia sentences to extract")
    parser.add_argument("--max_articles", type=int, default=10000,
                        help="Max Wikipedia articles to scan")
    args = parser.parse_args()

    # Load source sentences
    sentences = load_sentences(args.max_sentences, args.max_articles)
    if not sentences:
        print("ERROR: No sentences extracted.")
        sys.exit(1)

    injector = ErrorInjector()
    test_set = {
        "metadata": {
            "generated": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "seed": args.seed,
            "source_sentences": len(sentences),
        },
        "tests": {},
    }

    print(f"Generating test set (seed={args.seed})...\n")

    # Character-level error types
    char_types = [
        ("double_consonant_drop", "_drop_double_consonant"),
        ("double_consonant_add", "_add_double_consonant"),
        ("vowel_swap", "_swap_vowel"),
        ("transposition", "_transpose"),
        ("letter_drop", "_drop_letter"),
        ("letter_duplicate", "_duplicate_letter"),
        ("silent_prefix_drop", "_drop_silent_prefix"),
        ("dt_confusion", "_confuse_dt"),
    ]

    for name, fn_name in char_types:
        tests = generate_char_error_tests(
            injector, fn_name, sentences, N_PER_ERROR_TYPE, args.seed
        )
        test_set["tests"][name] = tests
        print(f"  {name:30s} {len(tests):>3} cases")

    # Phrase-level error types
    og_aa = generate_og_aa_tests(sentences, N_PER_ERROR_TYPE, args.seed)
    test_set["tests"]["og_aa_confusion"] = og_aa
    print(f"  {'og_aa_confusion':30s} {len(og_aa):>3} cases")

    merges = generate_compound_merge_tests(sentences, N_PER_ERROR_TYPE, args.seed)
    test_set["tests"]["compound_merge"] = merges
    print(f"  {'compound_merge':30s} {len(merges):>3} cases")

    splits = generate_compound_split_tests(sentences, N_PER_ERROR_TYPE, args.seed)
    test_set["tests"]["compound_split"] = splits
    print(f"  {'compound_split':30s} {len(splits):>3} cases")

    # Clean text preservation
    clean = generate_clean_tests(sentences, N_CLEAN, args.seed)
    test_set["tests"]["clean_text"] = clean
    print(f"  {'clean_text':30s} {len(clean):>3} cases")

    # Correction filter (offline tests)
    filt = generate_filter_tests(sentences, injector, N_FILTER, args.seed)
    test_set["tests"]["correction_filter"] = filt
    print(f"  {'correction_filter':30s} {len(filt):>3} cases")

    # Total
    total = sum(len(v) for v in test_set["tests"].values())
    test_set["metadata"]["total_tests"] = total
    print(f"\n  {'TOTAL':30s} {total:>3} cases")

    # Save
    out = Path(args.output)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(test_set, f, ensure_ascii=False, indent=2)

    print(f"\nSaved → {out}")


if __name__ == "__main__":
    main()
