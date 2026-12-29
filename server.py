"""Inference Anatomy: server locale (solo stdlib + numpy). Avvio: python3 server.py [porta]"""
import atexit
import base64
import errno
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

import engine

ROOT = Path(__file__).parent
DATA = ROOT / "data"
OLLAMA = Path(os.environ.get("OLLAMA_MODELS", Path.home() / ".ollama/models"))
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
LLAMA_PORT = PORT + 1
QUANTS = ["Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "Q4_K_S", "Q4_0", "IQ4_XS", "Q3_K_M", "Q2_K"]
TENSOR_TYPES = ["q8_0", "q6_K", "q5_K", "q4_K", "q3_K", "q2_K"]
GROUPS = ["token_embd", "output", "attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"]
CHUNKS = "16"  # fisso: le KLD di prove diverse restano confrontabili
MAX_TOKENS = 48
heavy = threading.Lock()  # una sola operazione pesante alla volta, altrimenti le misure di velocità mentono


class UserError(Exception):
    """Messaggio per chi usa l'app: UserError(italiano, inglese)."""


# ---------- modelli ----------
def models():
    out = {}
    root = OLLAMA / "manifests"
    for f in sorted(p for p in root.rglob("*") if p.is_file() and not p.name.startswith(".")):
        try:
            layers = json.loads(f.read_text())["layers"]
        except (ValueError, KeyError):
            continue
        blob = next((l for l in layers if l["mediaType"].endswith("image.model")), None)
        path = blob and OLLAMA / "blobs" / blob["digest"].replace(":", "-")
        *host, name, tag = f.relative_to(root).parts
        prefix = "" if host == ["registry.ollama.ai", "library"] else "/".join(host).removeprefix("registry.ollama.ai/") + "/"
        is_gguf = bool(path and path.exists() and path.open("rb").read(4) == b"GGUF")
        out[f"{prefix}{name}:{tag}"] = {"path": str(path), "gguf": is_gguf, "id": blob["digest"][7:19] if blob else "",
                                       "bytes": sum(l["size"] for l in layers)}
    return out


def model(name):
    m = models().get(name)
    if not m or not m["gguf"]:
        raise UserError("Modello non trovato o non in formato GGUF.", "Model not found or not in GGUF format.")
    return m


def main_type(tensors):
    by = {}
    for t in tensors:
        by[t["type"]] = by.get(t["type"], 0) + t["params"]
    return max(by, key=by.get)


def api_models(_):
    rows = []
    for name, m in models().items():
        row = {"name": name, "bytes": m["bytes"], "gguf": m["gguf"]}
        if m["gguf"]:
            meta, tensors, _v = engine.read_gguf(m["path"])
            arch = meta["general.architecture"]
            row |= {"arch": arch, "type": main_type(tensors), "generates": f"{arch}.pooling_type" not in meta,
                    "forward": arch in engine.FORWARD_ARCHS and f"{arch}.pooling_type" not in meta}
        rows.append(row)
    return rows


def api_file(q):
    m = model(q["model"])
    meta, tensors, version = engine.read_gguf(m["path"])
    short = {k: (v if not isinstance(v, list) else {"len": len(v), "head": v[:6]}) for k, v in meta.items()}
    arch = meta["general.architecture"]
    h = lambda k, d=None: meta.get(f"{arch}.{k}", d)
    heads = h("attention.head_count")
    kv_heads = h("attention.head_count_kv", heads)
    return {"version": version, "meta": short, "bytes": os.path.getsize(m["path"]), "type": main_type(tensors),
            "tensors": [t | {"group": engine.group_of(t["name"])} for t in tensors],
            "arch": {"name": arch, "layers": h("block_count"), "embd": h("embedding_length"), "ff": h("feed_forward_length"),
                     "heads": heads, "kv_heads": kv_heads, "ctx": h("context_length"),
                     "d_head": h("attention.key_length") or h("embedding_length") // heads,
                     "vocab": len(meta.get("tokenizer.ggml.tokens", []))}}


def f16(m):
    """Copia F16 del modello, creata una volta e tenuta in data/f16. Se è già a 16 bit si usa l'originale."""
    if {t["type"] for t in engine.read_gguf(m["path"])[1]} <= {"F16", "F32"}:
        return m["path"]
    dst = DATA / "f16" / f"{m['id']}.gguf"
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(".tmp")
        run(["llama-quantize", "--allow-requantize", m["path"], str(tmp), "F16"])
        tmp.rename(dst)
    return str(dst)


# ---------- processi llama.cpp ----------
job_proc = None


def run(cmd, track=False):
    """Esegue uno strumento llama.cpp; stdout e stderr separati, errore leggibile se fallisce."""
    global job_proc
    try:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace")
    except FileNotFoundError:
        raise UserError(f"{cmd[0]} non trovato: installa llama.cpp (brew install llama.cpp).",
                f"{cmd[0]} not found: install llama.cpp (brew install llama.cpp).")
    if track:
        job_proc = p
        if job["cancel"]:
            p.terminate()
    out, err = p.communicate()
    if p.returncode:
        tail = " ".join(err.strip().splitlines()[-3:])
        raise UserError(f"{cmd[0]} è uscito con codice {p.returncode}: {tail}", f"{cmd[0]} exited with code {p.returncode}: {tail}")
    return out, err


class LlamaServer:
    proc = name = None

    def stop(self):
        if self.proc:
            self.proc.terminate()
            self.proc.wait()
        self.proc = self.name = None

    def ensure(self, name):
        if self.name == name and self.proc.poll() is None:
            return
        self.stop()
        path = model(name)["path"]
        try:
            self.proc = subprocess.Popen(["llama-server", "-m", path, "--host", "127.0.0.1", "--port", str(LLAMA_PORT),
                                          "-c", "4096", "-np", "1", "--no-ui"],
                                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except FileNotFoundError:
            raise UserError("llama-server non trovato: installa llama.cpp (brew install llama.cpp).",
                "llama-server not found: install llama.cpp (brew install llama.cpp).")
        for _ in range(240):
            if self.proc.poll() is not None:
                self.proc = None
                raise UserError("llama-server non riesce a caricare questo modello.", "llama-server cannot load this model.")
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{LLAMA_PORT}/health", timeout=2)
                self.name = name
                return
            except OSError:
                time.sleep(0.25)
        self.stop()
        raise UserError("llama-server non risponde.", "llama-server is not responding.")

    def post(self, path, body):
        req = urllib.request.Request(f"http://127.0.0.1:{LLAMA_PORT}{path}", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            raise UserError(*["llama-server: " + e.read().decode("utf-8", "replace")[:300]] * 2)


llama = LlamaServer()


def exclusive(fn):
    def wrapped(q):
        if not heavy.acquire(blocking=False):
            raise UserError("Un'altra operazione è in corso: attendi che finisca (le misure di velocità vogliono la macchina libera).",
                "Another operation is running: wait for it to finish (speed measurements need the machine free).")
        try:
            return fn(q)
        finally:
            heavy.release()
    return wrapped


# ---------- percorso ----------
loaded = {}


def numpy_model(name):
    m = model(name)
    if m["id"] not in loaded:
        loaded.clear()  # un modello alla volta in RAM
        loaded[m["id"]] = engine.Model(f16(m))
    return loaded[m["id"]]


@exclusive
def api_forward(q):
    text = str(q.get("prompt", ""))
    if not text.strip():
        raise UserError("Scrivi un prompt.", "Write a prompt.")
    llama.ensure(q["model"])
    tokens = llama.post("/tokenize", {"content": text, "add_special": True, "with_pieces": True})["tokens"]
    if len(tokens) > MAX_TOKENS:
        raise UserError(f"Il prompt ha {len(tokens)} token: qui il limite è {MAX_TOKENS}, per tenere leggibile la matrice.",
                f"The prompt has {len(tokens)} tokens: the limit here is {MAX_TOKENS}, to keep the matrix readable.")
    ids = [t["id"] for t in tokens]
    try:
        mdl = numpy_model(q["model"])
    except ValueError as e:
        raise UserError(f"Questo modello non si può calcolare in numpy: {e}", f"This model cannot be computed in numpy: {e}")
    t0 = time.time()
    r = mdl.forward(ids)
    seconds = time.time() - t0
    ref = llama.post("/completion", {"prompt": ids, "n_predict": 1, "n_probs": 10, "temperature": 0})
    ref = {t["id"]: float(np.exp(t["logprob"])) for t in ref["completion_probabilities"][0]["top_logprobs"]}
    top = np.argsort(-r["probs"])[:10]
    attn = r["attn"]
    return {"tokens": [{"id": i, "piece": engine.piece(mdl.meta, i)} for i in ids], "seconds": seconds,
            "attn_shape": attn.shape, "attn": base64.b64encode((attn * 255).round().astype(np.uint8).tobytes()).decode(),
            "lens": r["lens"], "contrib": r["contrib"],
            "top": [{"piece": engine.piece(mdl.meta, int(i)), "p": float(r["probs"][i]), "ref": ref.get(int(i))} for i in top]}


# ---------- generazione ----------
def num(q, key, lo, hi, default):
    try:
        return min(hi, max(lo, float(q.get(key, default))))
    except (TypeError, ValueError):
        raise UserError(f"Valore non valido per {key}.", f"Invalid value for {key}.")


@exclusive
def api_generate(q):
    text = str(q.get("prompt", ""))
    if not text.strip():
        raise UserError("Scrivi un prompt.", "Write a prompt.")
    llama.ensure(q["model"])
    if q.get("chat"):
        text = llama.post("/apply-template", {"messages": [{"role": "user", "content": text}]})["prompt"]
    r = llama.post("/completion", {
        "prompt": text, "n_predict": int(num(q, "n", 1, 256, 48)), "n_probs": 100, "cache_prompt": False, "min_p": 0,
        "temperature": num(q, "temperature", 0, 3, 0.8), "top_k": int(num(q, "top_k", 0, 1000, 40)),
        "top_p": num(q, "top_p", 0, 1, 0.95)})
    return {"prompt": r["prompt"], "stop": r["stop_type"], "timings": r["timings"],
            "tokens": [{"piece": t["token"], "id": t["id"], "p": float(np.exp(t["logprob"])),
                        "top": [[c["token"], round(c["logprob"], 4), c["id"]] for c in t["top_logprobs"]]}
                       for t in r["completion_probabilities"]]}


# ---------- quantizzazione ----------
@exclusive
def api_weights(q):
    """Statistiche e campione di pesi reali di un tensore, per il microscopio."""
    path = f16(model(q["model"]))
    t = next((t for t in engine.read_gguf(path)[1] if t["name"] == q.get("tensor")), None)
    if not t or len(t["shape"]) < 2:
        raise UserError("Tensore non disponibile.", "Tensor not available.")
    w = np.fromfile(path, {"F32": np.float32, "F16": np.float16}[t["type"]], t["params"], offset=t["offset"]).astype(np.float32)
    lim = float(np.quantile(np.abs(w[:: max(1, w.size // 1_000_000)]), 0.9995))
    hist, _ = np.histogram(w, bins=61, range=(-lim, lim))
    row = t["shape"][0]
    return {"std": float(w.std()), "max": float(np.abs(w).max()), "lim": lim, "hist": hist.tolist(),
            "sample": np.round(w[: row * max(1, 8192 // row)][:8192], 6).tolist()}


def store(m):
    return DATA / "results" / f"{m['id']}.json"


def results(m):
    return json.loads(store(m).read_text()) if store(m).exists() else []


def recipe_key(v):
    return json.dumps([v["type"], v["imatrix"], sorted(v["overrides"].items())])


def quant_args(v, imatrix="imatrix.gguf"):
    args = ["--allow-requantize"] + (["--imatrix", imatrix] if v["imatrix"] else [])
    for g, t in sorted(v["overrides"].items()):
        args += {"token_embd": ["--token-embedding-type", t], "output": ["--output-tensor-type", t]}.get(
            g, ["--tensor-type", f"{g}={t}"])
    return args


def bench(path):
    rows = json.loads(run(["llama-bench", "-m", path, "-p", "512", "-n", "128", "-r", "5", "-o", "json"], track=True)[0])
    pp, tg = next(r for r in rows if r["n_prompt"]), next(r for r in rows if r["n_gen"])
    return {"pp": pp["avg_ts"], "pp_sd": pp["stddev_ts"], "tg": tg["avg_ts"], "tg_sd": tg["stddev_ts"], "bytes": tg["model_size"]}


def parse_kl(text):
    """Ultima riga della tabella per chunk (media cumulata) di llama-perplexity --kl-divergence."""
    row = re.findall(r"^\s*\d+((?:\s+-?[\d.]+\s+±\s+[\d.]+(?:\s+%)?){5})\s*$", text, re.M)
    if not row:
        raise UserError("Output di llama-perplexity non riconosciuto.", "Unrecognized llama-perplexity output.")
    v = [float(x) for x in re.findall(r"-?[\d.]+", row[-1])]
    return {"ppl": v[0], "dlnppl": v[2], "dlnppl_err": v[3], "kld": v[4], "kld_err": v[5], "same_top": v[8]}


job = {"running": False, "cancel": False, "done": 0, "total": 0, "step": ["", ""], "error": None, "model": None}


def lab_worker(name, m, variants):
    tmp, kld, imatrix = DATA / "variant.gguf", DATA / "base.kld", DATA / f"imatrix-{m['id']}.gguf"
    try:
        llama.stop()  # libera la GPU
        loaded.clear()
        eval_txt, calib_txt = str(DATA / "eval.txt"), str(DATA / "calibration.txt")
        job["step"] = ["Riferimento: velocità", "Reference: speed"]
        ref = bench(m["path"])
        job["step"] = ["Riferimento: distribuzioni di probabilità sul testo di prova", "Reference: probability distributions on the test text"]
        _, err = run(["llama-perplexity", "-m", m["path"], "-f", eval_txt, "-c", "512", "--chunks", CHUNKS,
                      "--kl-divergence-base", str(kld)], track=True)
        ref["ppl"] = float(re.search(r"PPL = ([\d.]+)", err)[1])
        if any(v["imatrix"] for v in variants) and not imatrix.exists():
            job["step"] = ["Matrice di importanza (una volta sola per modello)", "Importance matrix (only once per model)"]
            part = imatrix.with_name("imatrix.tmp.gguf")
            run(["llama-imatrix", "-m", m["path"], "-f", calib_txt, "-o", str(part), "-c", "512", "--chunks", "100", "--no-ppl"], track=True)
            part.rename(imatrix)
        for v in variants:
            label = v["type"] + (" + imatrix" if v["imatrix"] else "") + "".join(f" {g}={t}" for g, t in v["overrides"].items())
            job["step"] = [f"{label}: quantizzazione", f"{label}: quantization"]
            run(["llama-quantize", *quant_args(v, str(imatrix)), m["path"], str(tmp), v["type"]], track=True)
            job["step"] = [f"{label}: velocità", f"{label}: speed"]
            res = bench(str(tmp))
            job["step"] = [f"{label}: qualità", f"{label}: quality"]
            out, _ = run(["llama-perplexity", "-m", str(tmp), "--kl-divergence-base", str(kld), "--kl-divergence"], track=True)
            res |= parse_kl(out) | v | {"ref": ref, "at": time.strftime("%Y-%m-%d %H:%M"),
                                        "cmd": " ".join(["llama-quantize", *quant_args(v), "modello.gguf", "variante.gguf", v["type"]])}
            rows = [r for r in results(m) if recipe_key(r) != recipe_key(v)] + [res]
            store(m).parent.mkdir(parents=True, exist_ok=True)
            part = store(m).with_suffix(".tmp")
            part.write_text(json.dumps(rows))
            part.rename(store(m))
            job["done"] += 1
    except Exception as e:
        if not job["cancel"]:
            job["error"] = e.args if isinstance(e, UserError) else [f"{type(e).__name__}: {e}"] * 2
    finally:
        tmp.unlink(missing_ok=True)
        kld.unlink(missing_ok=True)
        job.update(running=False, step=["", ""])
        heavy.release()


def api_lab(q):
    m = model(q["model"])
    return {"job": job, "results": results(m), "path": m["path"], "has_text": (DATA / "eval.txt").exists() and (DATA / "calibration.txt").exists()}


def api_lab_run(q):
    m = model(q["model"])
    if not (DATA / "eval.txt").exists() or not (DATA / "calibration.txt").exists():
        raise UserError("Mancano data/eval.txt e data/calibration.txt: vedi README.",
                "data/eval.txt and data/calibration.txt are missing: see the README.")
    variants = []
    for v in q.get("variants") or []:
        ov = v.get("overrides") or {}
        if v.get("type") not in QUANTS or not all(g in GROUPS and t in TENSOR_TYPES for g, t in ov.items()):
            raise UserError("Ricetta non valida.", "Invalid recipe.")
        variants.append({"type": v["type"], "imatrix": bool(v.get("imatrix")), "overrides": ov})
    if not 1 <= len(variants) <= 30:
        raise UserError("Scegli almeno una variante.", "Choose at least one variant.")
    if not heavy.acquire(blocking=False):
        raise UserError("Un'altra operazione è in corso: attendi che finisca.",
                "Another operation is running: wait for it to finish.")
    job.update(running=True, cancel=False, done=0, total=len(variants), step=["Avvio", "Starting"], error=None, model=q["model"])
    threading.Thread(target=lab_worker, args=(q["model"], m, variants), daemon=True).start()
    return {"ok": True}


def api_lab_cancel(_):
    job["cancel"] = True
    if job["running"] and job_proc:
        job_proc.terminate()
    return {"ok": True}


# ---------- HTTP ----------
API = {"models": api_models, "file": api_file, "forward": api_forward, "generate": api_generate, "weights": api_weights,
       "lab": api_lab, "lab/run": api_lab_run, "lab/cancel": api_lab_cancel}


STATIC = {"index.html": "text/html", "app.js": "text/javascript", "style.css": "text/css"}


class Handler(BaseHTTPRequestHandler):
    def send(self, code, body, ctype="application/json"):
        body = body if isinstance(body, bytes) else json.dumps(body, default=str).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def local(self):  # contro DNS rebinding: altri siti non devono poter parlare con questo server
        return self.headers.get("Host") in (f"localhost:{PORT}", f"127.0.0.1:{PORT}")

    def do_GET(self):
        if not self.local():
            return self.send(403, {"error": "Host non ammesso"})
        name = self.path.split("?")[0].lstrip("/") or "index.html"
        if name in STATIC:
            return self.send(200, (ROOT / "web" / name).read_bytes(), STATIC[name])
        self.send(404, {"error": "Non trovato"})

    def do_POST(self):
        fn = API.get(self.path.removeprefix("/api/"))
        if not self.local() or self.headers.get("Content-Type") != "application/json":
            return self.send(403, {"error": "Richiesta non ammessa"})
        if not fn:
            return self.send(404, {"error": "Non trovato"})
        try:
            q = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            self.send(200, fn(q))
        except UserError as e:
            self.send(400, {"error": e.args[self.headers.get("X-Lang") == "en"]})
        except (ValueError, KeyError, AttributeError) as e:
            self.send(400, {"error": f"Richiesta non valida / Invalid request: {e}"})
        except BrokenPipeError:
            pass

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    atexit.register(llama.stop)
    atexit.register(lambda: job_proc and job_proc.poll() is None and job_proc.terminate())
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    try:
        httpd = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    except OSError as e:
        if e.errno != errno.EADDRINUSE:
            raise
        sys.exit(f"La porta {PORT} è occupata: forse l'app è già aperta su http://localhost:{PORT}\n"
                 f"Altrimenti scegli un'altra porta: bash start.command {PORT + 10}")
    print(f"Inference Anatomy: http://localhost:{PORT}  (Ctrl+C per chiudere)")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
