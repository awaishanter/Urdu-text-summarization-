# Colab (T4 GPU) mein chalayein. Pehle mt5_200.csv aur gpt2_200.csv /content/ folder mein honi chahiye.
# Cell 1:  !pip install -q transformers sentencepiece accelerate
# Cell 2:  !python /content/ablation_only.py        (takreeban 15-20 minute)
# Output:  ablation_results.csv  (auto-download hoti hai; warna left folder icon se download karein)
import re, time, numpy as np, pandas as pd, torch
from collections import Counter
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, AutoModelForCausalLM

N = 100                                   # pehle 100 articles
device = "cuda" if torch.cuda.is_available() else "cpu"
base = pd.read_csv("/content/mt5_200.csv").fillna("").iloc[:N]
SRC, REF = base["source"].tolist(), base["reference"].tolist()
DEF_MT5 = base["generated"].tolist()
DEF_GPT2 = pd.read_csv("/content/gpt2_200.csv").fillna("").iloc[:N]["generated"].tolist()

PUNCT = r'[\u06D4\u060C\u061F\u061B!"\'()\[\]{}.,:;\-–—…«»]'
def tok(s): return re.sub(PUNCT, " ", s).split()
def ng(t, n): return [tuple(t[i:i + n]) for i in range(len(t) - n + 1)]
def f1(p, r, c):
    if not p or not r or c == 0: return 0.0
    a, b = c / p, c / r
    return 2 * a * b / (a + b)
def ov(a, b, n):
    ca, cb = Counter(ng(a, n)), Counter(ng(b, n))
    return sum(min(v, cb[k]) for k, v in ca.items())
def lcs(a, b):
    dp = [0] * (len(b) + 1)
    for x in a:
        prev = 0
        for j, y in enumerate(b, 1):
            cur = dp[j]; dp[j] = prev + 1 if x == y else max(dp[j], dp[j - 1]); prev = cur
    return dp[-1]
def rouge(g, r):
    g, r = tok(g), tok(r)
    return (f1(len(g), len(r), ov(g, r, 1)), f1(max(len(g) - 1, 0), max(len(r) - 1, 0), ov(g, r, 2)),
            f1(len(g), len(r), lcs(g, r)))

rows = []
def record(model, setting, gens):
    sc = np.array([rouge(g, r) for g, r in zip(gens, REF)])
    rows.append(dict(Model=model, Setting=setting, N=len(gens), R1=sc[:, 0].mean(), R2=sc[:, 1].mean(),
                     RL=sc[:, 2].mean(), AvgWords=float(np.mean([len(g.split()) for g in gens]))))
    print(model, setting, "R1 %.3f R2 %.3f RL %.3f" % (rows[-1]["R1"], rows[-1]["R2"], rows[-1]["RL"]), flush=True)
    pd.DataFrame(rows).to_csv("ablation_results.csv", index=False, encoding="utf-8")

def gen_s2s(t, m, texts, max_in=512, beams=4, max_new=64, bs=4):
    out = []
    for i in range(0, len(texts), bs):
        enc = t(texts[i:i + bs], return_tensors="pt", truncation=True, max_length=max_in, padding=True).to(device)
        with torch.no_grad():
            ids = m.generate(**enc, num_beams=beams, max_new_tokens=max_new, no_repeat_ngram_size=3)
        out += t.batch_decode(ids, skip_special_tokens=True)
    return out
def gen_gpt2(t, m, texts, prompt="\nخلاصہ:", max_in=400, max_new=60):
    suf = t(prompt, return_tensors="pt").input_ids
    out = []
    for x in texts:
        ids = t(x, return_tensors="pt", truncation=True, max_length=max_in).input_ids
        inp = torch.cat([ids, suf], 1).to(device)
        with torch.no_grad():
            o = m.generate(inp, max_new_tokens=max_new, do_sample=False, no_repeat_ngram_size=3,
                           pad_token_id=t.eos_token_id)
        out.append(t.decode(o[0, inp.shape[1]:], skip_special_tokens=True))
    return out

T0 = time.time()
# ---- mT5 ----
record("mT5", "default (512 in, 4 beams, 64 out)", DEF_MT5)
t = AutoTokenizer.from_pretrained("csebuetnlp/mT5_multilingual_XLSum")
m = AutoModelForSeq2SeqLM.from_pretrained("csebuetnlp/mT5_multilingual_XLSum").to(device).eval()
for name, kw in [("1 beam (greedy)", dict(beams=1)), ("8 beams", dict(beams=8, bs=2)),
                 ("input 128 tokens", dict(max_in=128)), ("input 256 tokens", dict(max_in=256)),
                 ("output max 32 tokens", dict(max_new=32)), ("output max 128 tokens", dict(max_new=128))]:
    record("mT5", name, gen_s2s(t, m, SRC, **kw)); print("  %.0f s" % (time.time() - T0), flush=True)
del m; torch.cuda.empty_cache()
# ---- GPT-2 ----
record("GPT-2", "default (prompt 1, 400 in, 60 out)", DEF_GPT2)
t = AutoTokenizer.from_pretrained("Imran1/gpt2-urdu-news")
m = AutoModelForCausalLM.from_pretrained("Imran1/gpt2-urdu-news").to(device).eval()
for name, kw in [("prompt 2 (مختصر یہ کہ)", dict(prompt="\nمختصر یہ کہ")),
                 ("prompt 3 (خلاصہ یہ ہے کہ)", dict(prompt="\nخلاصہ یہ ہے کہ")),
                 ("input 200 tokens", dict(max_in=200)), ("input 800 tokens", dict(max_in=800))]:
    record("GPT-2", name, gen_gpt2(t, m, SRC, **kw)); print("  %.0f s" % (time.time() - T0), flush=True)
print("\nDONE. File: ablation_results.csv")
try:
    from google.colab import files; files.download("ablation_results.csv")
except Exception: pass
