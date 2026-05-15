import difflib

with open("testfiles/pre-corr.txt", "r", encoding="utf-8") as f:
    pre = f.read()
with open("testfiles/post-corr.txt", "r", encoding="utf-8") as f:
    post = f.read()

pre_sentences = [s.strip() for s in pre.replace("\r\n", "\n").split("\n") if s.strip()]
post_sentences = [s.strip() for s in post.replace("\r\n", "\n").split("\n") if s.strip()]

matcher = difflib.SequenceMatcher(None, pre_sentences, post_sentences)

print("DIFFERENCES FOUND:\n")
count = 0
for tag, i1, i2, j1, j2 in matcher.get_opcodes():
    if tag == "replace":
        for pre_line, post_line in zip(pre_sentences[i1:i2], post_sentences[j1:j2]):
            if pre_line != post_line:
                print(f"FØR:  {pre_line}")
                print(f"ETTER: {post_line}")
                print()
                count += 1

print(f"Totalt: {count} endringar")
