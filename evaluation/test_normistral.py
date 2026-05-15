import requests
import json

def correct(text):
    response = requests.post("http://localhost:11434/api/generate", json={
        "model": "normistral",
        "prompt": text,
        "stream": False,
        "options": {
            "temperature": 0.5,
            "top_k": 40,
            "top_p": 0.9,
            "stop": ["### Input", "### Instruction"]
        }
    })
    return response.json()["response"].strip()

with open("test_cases.json", "r", encoding="utf-8") as f:
    test_cases = json.load(f)

total = 0
correct_count = 0

for category, tests in test_cases.items():
    print(f"\n{'='*60}")
    print(f"  {category}")
    print(f"{'='*60}")

    cat_total = 0
    cat_correct = 0

    for test in tests:
        output = correct(test["input"])
        match = output == test["expected"]

        total += 1
        cat_total += 1
        if match:
            correct_count += 1
            cat_correct += 1

        status = "OK" if match else "Fail"
        print(f"\n{status} {test['description']}")
        if not match:
            print(f"   INN:      {test['input']}")
            print(f"   FORVENTA: {test['expected']}")
            print(f"   FEKK:     {output}")

    print(f"\n  Resultat: {cat_correct}/{cat_total}")

print(f"\n{'='*60}")
print(f"TOTALT: {correct_count}/{total} ({correct_count/total*100:.0f}%)")
print(f"{'='*60}")
