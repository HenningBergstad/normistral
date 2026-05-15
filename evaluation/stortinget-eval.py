import difflib
import requests
import re

def normalize(text):
    return re.sub(r' +', ' ', text).strip()

def word_level_score(output, expected):
    return difflib.SequenceMatcher(None, output.split(), expected.split()).ratio()

def read_lines(filepath):
    with open(filepath, "r", encoding="utf-8") as f:
        return [s.strip() for s in f.read().replace("\r\n", "\n").split("\n") if s.strip()]

pre_lines = read_lines("testfiles/pre-corr.txt")
post_lines = read_lines("testfiles/post-corr.txt")
bm_lines = read_lines("testfiles/pre-trans.txt")

matcher = difflib.SequenceMatcher(None, pre_lines, post_lines)
pairs = []
for tag, i1, i2, j1, j2 in matcher.get_opcodes():
    if tag == "replace":
        for idx, (pre, post) in enumerate(zip(pre_lines[i1:i2], post_lines[j1:j2])):
            if pre != post:
                pairs.append((pre, post, bm_lines[i1 + idx]))

def correct_with_bokmal(nynorsk, bokmal):
    prompt = f"### Bokmål:\n{bokmal}\n\n### Nynorsk (Apertium):\n{nynorsk}\n\n### Korrigert nynorsk:\n"
    response = requests.post("http://localhost:11434/api/generate", json={
        "model": "normistral",
        "prompt": prompt,
        "system": "Du får ein bokmålstekst og ei automatisk nynorskomsetjing. Korriger feil i nynorskteksten. Svar berre med den korrigerte nynorskteksten.",
        "stream": False,
        "options": {"temperature": 0.5, "top_k": 40, "top_p": 0.9,
                    "num_predict": 2048, "stop": ["### Bokmål", "### Nynorsk", "### Instruction"]}
    })
    return response.json()["response"].strip()

exact = exact_norm = 0
word_scores = []

for i, (pre, post, bm) in enumerate(pairs):
    output = correct_with_bokmal(pre, bm)
    out_norm = normalize(output)
    post_norm = normalize(post)

    is_exact = output == post
    is_exact_norm = out_norm == post_norm
    wscore = word_level_score(out_norm, post_norm)

    if is_exact: exact += 1
    if is_exact_norm: exact_norm += 1
    word_scores.append(wscore)

    status = "✅" if is_exact_norm else ("~" if wscore > 0.98 else "❌")
    print(f"{status} [{i+1}/{len(pairs)}] word similarity: {wscore:.3f}")
    if not is_exact_norm:
        print(f"  INN:      {pre}")
        print(f"  BM:       {bm}")
        print(f"  FORVENTA: {post}")
        print(f"  FEKK:     {output}")
    print()

print(f"\n{'='*50}")
print(f"Exact match:            {exact}/72 (baseline: 3/72)")
print(f"Exact (normalisert):    {exact_norm}/72 (baseline: 4/72)")
print(f"Gjennomsnittleg ord-likskap: {sum(word_scores)/len(word_scores):.3f} (baseline: 0.969)")
print(f"{'='*50}")
