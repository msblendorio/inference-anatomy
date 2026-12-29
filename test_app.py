"""Controllo di correttezza: il forward pass in numpy deve dare le stesse probabilità di llama.cpp.
Avvia prima server.py, poi: python3 test_app.py"""
import json
import sys
import urllib.request

import server

URL = f"http://localhost:{server.PORT}/api/"


def post(path, **body):
    req = urllib.request.Request(URL + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=300))


TABLE = """
chunk             PPL               ln(PPL(Q)/PPL(base))          KL Divergence              Δp RMS            Same top p
   7      13.9217 ±    0.9254       0.04209 ±    0.00744       0.03499 ±    0.00117     4.282 ±  0.169 %    90.644 ±  0.689 %
   8      14.9007 ±    0.9459      -0.04526 ±    0.00702       0.03600 ±    0.00115     4.427 ±  0.176 %    90.245 ±  0.657 %
"""
kl = server.parse_kl(TABLE)
assert (kl["ppl"], kl["dlnppl"], kl["kld"], kl["same_top"]) == (14.9007, -0.04526, 0.036, 90.245), kl

worst = 0
for m in post("models"):
    if not m.get("forward"):
        continue
    for prompt in ("The capital of France is", "La fotosintesi è il processo con cui le piante"):
        r = post("forward", model=m["name"], prompt=prompt)
        diff = max(abs(t["p"] - t["ref"]) for t in r["top"][:5] if t["ref"] is not None)
        same = r["top"][0]["ref"] == max(t["ref"] or 0 for t in r["top"])
        print(f"{m['name']:<16} {r['seconds']:.2f}s  scarto max {diff:.4f}  top-1 {'=' if same else '≠'}  {r['top'][0]['piece']!r}")
        worst = max(worst, diff)
if worst > 0.03:
    sys.exit(f"FALLITO: scarto {worst:.3f}")
print("OK")
