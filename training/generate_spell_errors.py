#!/usr/bin/env python3
"""
generate_spell_errors.py — Synthetic bokmål spell-check training data generator

Takes clean bokmål sentences from Norwegian Wikipedia, injects realistic
spelling errors at variable density (1–8 per sentence), and outputs
Alpaca-format JSON for fine-tuning a spell-check model.

Uses quota-aware generation: each error type has a target derived from its
weight. Over-represented types are throttled; underrepresented types get a
targeted fill pass. This ensures balanced training data.

Usage:
    pip install datasets
    python generate_spell_errors.py -n 20000 --clean_pct 0.15 -o spell-check-train-v2.json
    python generate_spell_errors.py --preview 5
"""

import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path


# ============================================================
# Constants
# ============================================================

INSTRUCTION = "Rett stavefeil i denne bokmålsteksten:"

ERROR_COUNT_WEIGHTS = {1: 25, 2: 22, 3: 18, 4: 13, 5: 9, 6: 6, 7: 4, 8: 3}

MIN_WORDS = 5
MAX_WORDS = 50
MIN_CHAR_ERROR_WORD_LEN = 3

VOWELS = set("aeiouyæøå")
CONSONANTS = set("bcdfghjklmnpqrstvwxz")

VOWEL_SWAP_PAIRS = [
    ("e", "æ"), ("æ", "e"), ("y", "i"), ("i", "y"),
    ("ø", "o"), ("o", "ø"), ("u", "o"), ("o", "u"),
]
DIGRAPH_SWAP_PAIRS = [("ei", "ie"), ("ie", "ei")]

SILENT_PREFIXES = ["hj", "hv", "gj"]

# Phrase-level error weights (same system as character-level)
PHRASE_WEIGHTS = {
    "og_aa_swap": 20,
    "compound_merge": 12,
    "compound_split": 12,
}

# Correct multi-word → incorrect merge
COMPOUND_MERGES = {
    "i dag": "idag", "i går": "igår", "i morgen": "imorgen",
    "i kveld": "ikveld", "i fjor": "ifjor", "i gang": "igang",
    "i stand": "istand", "i blant": "iblant", "i mellom": "imellom",
    "i hvert fall": "ihvertfall",
    "etter hvert": "etterhvert", "i så fall": "isåfall",
    "om bord": "ombord", "over bord": "overbord",
    "på nytt": "pånytt", "til dels": "tildels",
    "til sammen": "tilsammen", "til stede": "tilstede",
    "en del": "endel", "den gang": "dengang",
    "like fullt": "likefullt", "så klart": "såklart",
    "så vidt": "såvidt",
}

# Correct compound → incorrect split
COMPOUND_SPLITS = {
    "istedenfor": "i stedenfor",
    "dersom": "der som", "overhodet": "over hodet",
    "dessuten": "dess uten", "imidlertid": "i midlertid",
    "likevel": "like vel", "allikevel": "allike vel",
    "tilbake": "til bake", "fortsatt": "fort satt",
    "kanskje": "kan skje", "hvorfor": "hvor for",
    "hvordan": "hvor dan", "fordi": "for di",
    "fremdeles": "frem deles", "selvfølgelig": "selv følgelig",
}


# ============================================================
# Error injector
# ============================================================

class ErrorInjector:
    """Injects realistic Norwegian bokmål spelling errors into clean text."""

    def __init__(self):
        self.stats = Counter()
        self.char_errors = [
            (self._drop_double_consonant, 18),
            (self._add_double_consonant, 15),
            (self._swap_vowel, 15),
            (self._transpose, 17),
            (self._drop_letter, 15),
            (self._duplicate_letter, 8),
            (self._drop_silent_prefix, 15),
            (self._confuse_dt, 8),
        ]
        self.phrase_weights = PHRASE_WEIGHTS
        self._char_fn_map = {fn.__name__: fn for fn, _ in self.char_errors}

    # ---- Quota computation ----

    def compute_quotas(self, target_total):
        """Derive per-type quotas from weights. Single source of truth."""
        all_weights = {fn.__name__: w for fn, w in self.char_errors}
        all_weights.update(self.phrase_weights)
        total = sum(all_weights.values())
        return {k: max(1, int(v / total * target_total)) for k, v in all_weights.items()}

    # ---- Character-level errors ----

    def _drop_double_consonant(self, word):
        """komme → kome, sette → sete"""
        matches = list(re.finditer(r'([bcdfghjklmnpqrstvwxz])\1', word, re.IGNORECASE))
        if not matches:
            return word, False
        m = random.choice(matches)
        return word[:m.start()] + word[m.start() + 1:], True

    def _add_double_consonant(self, word):
        """kake → kakke — double a single consonant between vowels"""
        lower = word.lower()
        candidates = [
            i for i in range(1, len(word) - 1)
            if lower[i] in CONSONANTS
            and lower[i - 1] in VOWELS
            and lower[i + 1] in VOWELS
        ]
        if not candidates:
            return word, False
        pos = random.choice(candidates)
        return word[:pos] + word[pos] + word[pos:], True

    def _swap_vowel(self, word):
        """Swap a vowel for a confusable one (e↔æ, ei↔ie, etc.)"""
        lower = word.lower()
        pairs = list(DIGRAPH_SWAP_PAIRS)
        random.shuffle(pairs)
        for old, new in pairs:
            idx = lower.find(old)
            if idx != -1:
                repl = (new[0].upper() + new[1:]) if word[idx].isupper() else new
                return word[:idx] + repl + word[idx + len(old):], True
        pairs = list(VOWEL_SWAP_PAIRS)
        random.shuffle(pairs)
        for old, new in pairs:
            positions = [i for i, c in enumerate(lower) if c == old]
            if positions:
                pos = random.choice(positions)
                repl = new.upper() if word[pos].isupper() else new
                return word[:pos] + repl + word[pos + 1:], True
        return word, False

    def _transpose(self, word):
        """Swap two adjacent characters"""
        if len(word) < 3:
            return word, False
        start = 1 if word[0].isupper() else 0
        if start >= len(word) - 1:
            return word, False
        pos = random.randint(start, len(word) - 2)
        chars = list(word)
        chars[pos], chars[pos + 1] = chars[pos + 1], chars[pos]
        result = "".join(chars)
        return (result, True) if result != word else (word, False)

    def _drop_letter(self, word):
        """Remove a random interior letter"""
        if len(word) < 4:
            return word, False
        pos = random.randint(1, len(word) - 2)
        return word[:pos] + word[pos + 1:], True

    def _duplicate_letter(self, word):
        """Duplicate a random letter"""
        if len(word) < 3:
            return word, False
        pos = random.randint(1, len(word) - 1)
        return word[:pos] + word[pos] + word[pos:], True

    def _drop_silent_prefix(self, word):
        """hjemme → jemme, hvem → vem, gjøre → jøre"""
        lower = word.lower()
        for prefix in SILENT_PREFIXES:
            if lower.startswith(prefix) and len(word) > len(prefix):
                if word[0].isupper():
                    return word[1].upper() + word[2:], True
                return word[1:], True
        return word, False

    def _confuse_dt(self, word):
        """Confuse d/t at word endings (gjort→gjord, godt→gott)"""
        stripped = word.rstrip(".,;:!?\"')")
        punct = word[len(stripped):]
        lower = stripped.lower()
        if len(stripped) < 4:
            return word, False
        for old, new in [("dt", "tt"), ("tt", "dt"), ("gt", "kt"), ("kt", "gt")]:
            if lower.endswith(old):
                pos = len(stripped) - len(old)
                return stripped[:pos] + new + punct, True
        if lower.endswith("d") and not lower.endswith("dd"):
            c = "T" if stripped[-1].isupper() else "t"
            return stripped[:-1] + c + punct, True
        if lower.endswith("t") and not lower.endswith("tt") and not lower.endswith("dt"):
            c = "D" if stripped[-1].isupper() else "d"
            return stripped[:-1] + c + punct, True
        return word, False

    # ---- Phrase-level errors ----

    def _try_phrase_error(self, sentence, quotas=None):
        """Try og/å swap or compound merge/split on the full sentence string."""
        candidates = []

        for m in re.finditer(r'\bog\b', sentence):
            repl = "Å" if sentence[m.start()].isupper() else "å"
            candidates.append(("og_aa_swap",
                               sentence[:m.start()] + repl + sentence[m.end():]))
        for m in re.finditer(r'\bå\b', sentence):
            repl = "Og" if sentence[m.start()].isupper() else "og"
            candidates.append(("og_aa_swap",
                               sentence[:m.start()] + repl + sentence[m.end():]))

        lower_sent = sentence.lower()
        for correct, wrong in COMPOUND_MERGES.items():
            idx = lower_sent.find(correct)
            if idx != -1:
                end = idx + len(correct)
                before_ok = (idx == 0 or not sentence[idx - 1].isalpha())
                after_ok = (end >= len(sentence) or not sentence[end].isalpha())
                if before_ok and after_ok:
                    candidates.append(("compound_merge",
                                       sentence[:idx] + wrong + sentence[end:]))

        for correct, wrong in COMPOUND_SPLITS.items():
            pat = re.compile(r'\b' + re.escape(correct) + r'\b', re.IGNORECASE)
            m = pat.search(sentence)
            if m:
                orig = m.group()
                repl = (wrong[0].upper() + wrong[1:]) if orig[0].isupper() else wrong
                candidates.append(("compound_split",
                                   sentence[:m.start()] + repl + sentence[m.end():]))

        if candidates:
            if quotas:
                unmet = [c for c in candidates
                         if self.stats.get(c[0], 0) < quotas.get(c[0], float('inf'))]
                if unmet and random.random() < 0.9:
                    error_type, result = random.choice(unmet)
                else:
                    error_type, result = random.choice(candidates)
            else:
                error_type, result = random.choice(candidates)
            self.stats[error_type] += 1
            return result, True
        return sentence, False

    # ---- Main injection ----

    def _pick_char_error(self, quotas=None):
        """Weighted random selection, throttling types that have met their quota."""
        fns, weights = zip(*self.char_errors)
        if quotas:
            weights = [
                w * 0.1 if self.stats.get(fn.__name__, 0) >= quotas.get(fn.__name__, float('inf'))
                else w
                for fn, w in self.char_errors
            ]
        return random.choices(fns, weights=list(weights), k=1)[0]

    def inject_errors(self, sentence, num_errors, quotas=None):
        """Inject num_errors spelling errors into the sentence."""
        if num_errors <= 0:
            return sentence

        errors_applied = 0
        result = sentence

        for _ in range(min(num_errors, 2)):
            new_result, ok = self._try_phrase_error(result, quotas)
            if ok:
                result = new_result
                errors_applied += 1
                if errors_applied >= num_errors:
                    return result

        words = result.split()
        candidates = [
            i for i in range(len(words))
            if len(words[i].rstrip(".,;:!?\"'()")) >= MIN_CHAR_ERROR_WORD_LEN
            and not re.search(r'\d', words[i])
        ]
        random.shuffle(candidates)

        for idx in candidates:
            if errors_applied >= num_errors:
                break
            word = words[idx]
            tried = set()
            for _ in range(len(self.char_errors)):
                fn = self._pick_char_error(quotas)
                if fn.__name__ in tried:
                    continue
                tried.add(fn.__name__)
                new_word, ok = fn(word)
                if ok:
                    words[idx] = new_word
                    errors_applied += 1
                    self.stats[fn.__name__] += 1
                    break

        return " ".join(words)

    # ---- Targeted injection for filling quotas ----

    def inject_targeted_error(self, sentence, error_type):
        """Try to inject a single specific error type into the sentence."""
        if error_type in self._char_fn_map:
            fn = self._char_fn_map[error_type]
            words = sentence.split()
            candidates = [
                i for i in range(len(words))
                if len(words[i].rstrip(".,;:!?\"'()")) >= MIN_CHAR_ERROR_WORD_LEN
                and not re.search(r'\d', words[i])
            ]
            random.shuffle(candidates)
            for idx in candidates:
                new_word, ok = fn(words[idx])
                if ok:
                    words[idx] = new_word
                    self.stats[error_type] += 1
                    return " ".join(words), True
            return sentence, False

        candidates = []
        if error_type == "og_aa_swap":
            for m in re.finditer(r'\bog\b', sentence):
                repl = "Å" if sentence[m.start()].isupper() else "å"
                candidates.append(sentence[:m.start()] + repl + sentence[m.end():])
            for m in re.finditer(r'\bå\b', sentence):
                repl = "Og" if sentence[m.start()].isupper() else "og"
                candidates.append(sentence[:m.start()] + repl + sentence[m.end():])
        elif error_type == "compound_merge":
            lower_sent = sentence.lower()
            for correct, wrong in COMPOUND_MERGES.items():
                idx = lower_sent.find(correct)
                if idx != -1:
                    end = idx + len(correct)
                    before_ok = (idx == 0 or not sentence[idx - 1].isalpha())
                    after_ok = (end >= len(sentence) or not sentence[end].isalpha())
                    if before_ok and after_ok:
                        candidates.append(sentence[:idx] + wrong + sentence[end:])
        elif error_type == "compound_split":
            for correct, wrong in COMPOUND_SPLITS.items():
                pat = re.compile(r'\b' + re.escape(correct) + r'\b', re.IGNORECASE)
                m = pat.search(sentence)
                if m:
                    orig = m.group()
                    repl = (wrong[0].upper() + wrong[1:]) if orig[0].isupper() else wrong
                    candidates.append(sentence[:m.start()] + repl + sentence[m.end():])

        if candidates:
            result = random.choice(candidates)
            self.stats[error_type] += 1
            return result, True
        return sentence, False


# ============================================================
# Sentence extraction from Wikipedia
# ============================================================

def extract_sentences(text):
    """Extract clean, well-formed sentences from a Wikipedia article."""
    text = re.sub(r'\[\d+\]', '', text)
    text = re.sub(r'={2,}[^=]*={2,}', '', text)
    text = re.sub(r'https?://\S+', '', text)
    text = re.sub(r'\{\{.*?\}\}', '', text, flags=re.DOTALL)
    text = re.sub(r'\[\[(?:[^|\]]*\|)?([^\]]*)\]\]', r'\1', text)
    text = re.sub(r'\s+', ' ', text).strip()

    raw = re.split(r'(?<=[.!?])\s+(?=[A-ZÆØÅÉ])', text)

    clean = []
    for s in raw:
        s = s.strip()
        if not re.match(r'^[A-ZÆØÅÉ]', s):
            continue
        if not re.search(r'[.!?]$', s):
            continue
        words = s.split()
        if not (MIN_WORDS <= len(words) <= MAX_WORDS):
            continue
        if re.search(r'[{}\[\]|<>]', s):
            continue
        if s.startswith(('*', '#', '|', '!')):
            continue
        if not re.match(
            r'^[A-ZÆØÅÉÈÊËÀÂÄÖÜÏÎÔÛÙÇÑa-zæøåéèêëàâäöüïîôûùçñ'
            r'0-9\s.,;:!?\-–—\'\"()/&%]+$', s
        ):
            continue
        clean.append(s)
    return clean


def load_sentences(max_sentences=100000, max_articles=20000):
    """Load clean bokmål sentences from Norwegian Wikipedia via HuggingFace."""
    try:
        from datasets import load_dataset
    except ImportError:
        print("ERROR: 'datasets' package required.\n  pip install datasets")
        sys.exit(1)

    print("Loading Norwegian Wikipedia (streaming)...")
    print("(First run downloads ~1 GB; subsequent runs use cache)\n")

    ds = load_dataset(
        "wikimedia/wikipedia", "20231101.no",
        split="train", streaming=True
    )

    sentences = []
    n_articles = 0

    for article in ds:
        if n_articles >= max_articles or len(sentences) >= max_sentences:
            break
        text = article.get("text", "")
        if text:
            sentences.extend(extract_sentences(text))
        n_articles += 1
        if n_articles % 2000 == 0:
            print(f"  {n_articles:>6,} articles  →  {len(sentences):>8,} sentences")

    sentences = sentences[:max_sentences]
    print(f"\nDone: {len(sentences):,} sentences from {n_articles:,} articles\n")
    return sentences


# ============================================================
# Dataset generation
# ============================================================

def generate_dataset(sentences, num_examples, clean_pct=0.15, seed=42):
    """Generate Alpaca-format training examples with quota-aware error injection."""
    random.seed(seed)
    injector = ErrorInjector()

    num_clean = int(num_examples * clean_pct)
    num_corrupt = num_examples - num_clean

    estimated_instances = int(num_corrupt * 1.0)
    quotas = injector.compute_quotas(estimated_instances)

    print(f"  Quotas (derived from weights, target ~{estimated_instances:,} instances):")
    for k, v in sorted(quotas.items(), key=lambda x: -x[1]):
        print(f"    {k:30s}  {v:>5,}")

    error_counts = list(ERROR_COUNT_WEIGHTS.keys())
    error_weights = list(ERROR_COUNT_WEIGHTS.values())
    dataset = []

    # --- Phase 1: Main generation with quota-aware throttling ---
    print(f"\n  Phase 1: Generating with quota-aware throttling...")
    max_attempts = num_corrupt * 3
    for attempt in range(max_attempts):
        sentence = random.choice(sentences)
        n_errs = random.choices(error_counts, weights=error_weights, k=1)[0]
        n_errs = min(n_errs, max(1, len(sentence.split()) - 1))

        corrupted = injector.inject_errors(sentence, n_errs, quotas)
        if corrupted != sentence:
            dataset.append({
                "instruction": INSTRUCTION,
                "input": corrupted,
                "output": sentence,
            })

        if (attempt + 1) % 5000 == 0:
            met = sum(1 for k, v in quotas.items() if injector.stats.get(k, 0) >= v)
            print(f"    {attempt+1:>7,} attempts → {len(dataset):>6,} examples, "
                  f"{met}/{len(quotas)} quotas met")

        if len(dataset) >= num_corrupt:
            print(f"    All quotas met at {attempt+1:,} attempts")
            break

    # --- Phase 2: Targeted fill for unfilled quotas ---
    unfilled = {k: v - injector.stats.get(k, 0)
                for k, v in quotas.items()
                if injector.stats.get(k, 0) < v}

    if unfilled:
        print(f"\n  Phase 2: Filling {len(unfilled)} unfilled quotas...")
        shuffled_sentences = list(sentences)

        for error_type, remaining in sorted(unfilled.items(), key=lambda x: -x[1]):
            target = quotas[error_type]
            print(f"    {error_type:30s}  has {injector.stats.get(error_type, 0):>5,}, "
                  f"needs {remaining:>5,} more")

            random.shuffle(shuffled_sentences)
            fill_attempts = 0
            max_fill = remaining * 50

            for sentence in shuffled_sentences:
                if injector.stats.get(error_type, 0) >= target:
                    break
                if fill_attempts >= max_fill:
                    break
                fill_attempts += 1

                result, ok = injector.inject_targeted_error(sentence, error_type)
                if ok and result != sentence:
                    dataset.append({
                        "instruction": INSTRUCTION,
                        "input": result,
                        "output": sentence,
                    })

            actual = injector.stats.get(error_type, 0)
            status = "✓" if actual >= target else f"⚠ only {actual}"
            print(f"      → {actual:>5,} / {target:>5,}  {status}")

    # --- Phase 3: Clean examples ---
    for _ in range(num_clean):
        sentence = random.choice(sentences)
        dataset.append({
            "instruction": INSTRUCTION,
            "input": sentence,
            "output": sentence,
        })

    random.shuffle(dataset)

    # --- Stats ---
    total_errors = sum(injector.stats.values())
    print(f"\n{'=' * 60}")
    print(f"  Generated {len(dataset):,} total examples")
    print(f"    Corrupted : {len(dataset) - num_clean:,}")
    print(f"    Clean     : {num_clean:,}")
    print(f"\n  Error type breakdown:")
    for name, count in injector.stats.most_common():
        pct = count / total_errors * 100 if total_errors > 0 else 0
        quota = quotas.get(name, 0)
        met = "✓" if count >= quota else "✗"
        print(f"    {name:30s}  {count:>6,}  ({pct:4.1f}%)  "
              f"quota: {quota:>5,} {met}")
    print(f"{'=' * 60}\n")

    return dataset


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Generate synthetic bokmål spell-check training data",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("-n", "--num_examples", type=int, default=20000,
                        help="Total training examples to generate")
    parser.add_argument("-o", "--output", type=str, default="spell-check-train.json",
                        help="Output JSON file path")
    parser.add_argument("--max_sentences", type=int, default=100000,
                        help="Max source sentences to extract from Wikipedia")
    parser.add_argument("--max_articles", type=int, default=20000,
                        help="Max Wikipedia articles to process")
    parser.add_argument("--clean_pct", type=float, default=0.15,
                        help="Fraction of clean (no-error) examples (0.0–1.0)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility")
    parser.add_argument("--preview", type=int, default=0, metavar="N",
                        help="Preview N examples and exit (no file saved)")
    args = parser.parse_args()

    sentences = load_sentences(args.max_sentences, args.max_articles)
    if not sentences:
        print("ERROR: No sentences extracted. Check internet connection.")
        sys.exit(1)

    if args.preview > 0:
        random.seed(args.seed)
        injector = ErrorInjector()
        counts = list(ERROR_COUNT_WEIGHTS.keys())
        weights = list(ERROR_COUNT_WEIGHTS.values())
        print(f"--- Preview ({args.preview} examples) ---\n")
        for _ in range(args.preview):
            s = random.choice(sentences)
            n = random.choices(counts, weights=weights, k=1)[0]
            n = min(n, max(1, len(s.split()) - 1))
            c = injector.inject_errors(s, n)
            print(f"  [{n} error(s)]")
            print(f"  IN:  {c}")
            print(f"  OUT: {s}")
            print()
        return

    dataset = generate_dataset(
        sentences, args.num_examples, args.clean_pct, args.seed
    )

    out = Path(args.output)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(dataset, f, ensure_ascii=False, indent=2)

    print(f"Saved {len(dataset):,} examples → {out}")


if __name__ == "__main__":
    main()
