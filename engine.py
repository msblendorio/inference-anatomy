"""GGUF letto a mano + forward pass in numpy, scritto per essere letto.

I pesi quantizzati non vengono decodificati qui: llama-quantize converte il modello in F16
(codice ufficiale, ~1 s) e numpy legge quello.
"""
import math
import mmap
import re
import struct
from functools import lru_cache

import numpy as np

# ggml.h, enum ggml_type
TYPES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1", 10: "Q2_K",
         11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S",
         20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 24: "I8", 25: "I16", 26: "I32", 27: "I64",
         28: "F64", 29: "IQ1_M", 30: "BF16", 34: "TQ1_0", 35: "TQ2_0", 39: "MXFP4", 40: "NVFP4", 41: "Q1_0",
         42: "Q2_0"}
SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
FORWARD_ARCHS = ("llama", "qwen3", "gemma3")


@lru_cache(maxsize=16)
def read_gguf(path):
    """Restituisce (metadati, tensori, versione). Il file è: header, coppie chiave/valore, indice tensori, pesi."""
    with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:
        pos = 0

        def scalar(fmt):
            nonlocal pos
            v = struct.unpack_from("<" + fmt, m, pos)[0]
            pos += struct.calcsize("<" + fmt)
            return v

        def string():
            nonlocal pos
            n = scalar("Q")
            pos += n
            return m[pos - n:pos].decode("utf-8", "replace")

        def value(t):
            if t == 8:
                return string()
            if t == 9:
                item, n = scalar("I"), scalar("Q")
                return [value(item) for _ in range(n)]
            return scalar(SCALARS[t])

        if m[:4] != b"GGUF":
            raise ValueError("non è un file GGUF")
        pos = 4
        version, n_tensors, n_kv = scalar("I"), scalar("Q"), scalar("Q")
        meta = {}
        for _ in range(n_kv):
            key = string()
            meta[key] = value(scalar("I"))
        tensors = []
        for _ in range(n_tensors):
            name = string()
            shape = [scalar("Q") for _ in range(scalar("I"))]
            kind = scalar("I")
            tensors.append({"name": name, "shape": shape, "type": TYPES.get(kind, f"tipo {kind}"), "offset": scalar("Q")})
        align = meta.get("general.alignment", 32)
        start = (pos + align - 1) // align * align
        # la dimensione è la distanza dal tensore successivo (include i pochi byte di allineamento)
        order = sorted(tensors, key=lambda t: t["offset"])
        for t, nxt in zip(order, [t["offset"] for t in order[1:]] + [len(m) - start]):
            t["bytes"] = nxt - t["offset"]
            t["offset"] += start
            t["params"] = int(np.prod(t["shape"], dtype=np.int64))
    return meta, tensors, version


def _byte_decoder():
    """GPT-2 rappresenta ogni byte con un carattere stampabile: questa è la mappa inversa."""
    keep = [*range(33, 127), *range(161, 173), *range(174, 256)]
    rest = [b for b in range(256) if b not in keep]
    return {**{chr(b): b for b in keep}, **{chr(256 + i): b for i, b in enumerate(rest)}}


BYTES = _byte_decoder()


def piece(meta, i):
    tok = meta["tokenizer.ggml.tokens"][i]
    if meta.get("tokenizer.ggml.model") == "gpt2":
        if all(c in BYTES for c in tok):
            return bytes(BYTES[c] for c in tok).decode("utf-8", "replace")
        return tok
    return tok.replace("▁", " ")


def softmax(x):
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


class Model:
    """Transformer decoder-only: llama, qwen3 e gemma3 differiscono per pochi dettagli, segnati sotto."""

    def __init__(self, f16_path):
        self.meta, tensors, _ = read_gguf(f16_path)
        self.arch = self.meta["general.architecture"]
        if self.arch not in FORWARD_ARCHS:
            raise ValueError(f"{self.arch} (llama, qwen3, gemma3)")
        self.path, self.index = f16_path, {t["name"]: t for t in tensors}
        self.w = {n: self.load(n) for n in self.index}  # ponytail: tutto in RAM a float32, mmap per layer se servono >8B
        h = lambda k, d=None: self.meta.get(f"{self.arch}.{k}", d)
        self.n_layer, self.n_embd, self.n_head = h("block_count"), h("embedding_length"), h("attention.head_count")
        self.n_kv = h("attention.head_count_kv", self.n_head)
        self.d_head = h("attention.key_length", self.n_embd // self.n_head)
        self.eps = h("attention.layer_norm_rms_epsilon")
        self.base, self.base_local = h("rope.freq_base", 10000.0), h("rope.freq_base_swa", 10000.0)

    def load(self, name):
        t = self.index[name]
        dtype = {"F32": np.float32, "F16": np.float16}[t["type"]]
        return np.fromfile(self.path, dtype, t["params"], offset=t["offset"]).reshape(t["shape"][::-1]).astype(np.float32)

    def mul(self, name, x):
        """x · Wᵀ, scritto nell'ordine che OpenBLAS esegue 3-8 volte più in fretta."""
        return (self.w[name + ".weight"] @ x.T).T

    def norm(self, x, name):
        """RMSNorm: riporta ogni vettore a lunghezza media 1, poi lo riscala con pesi appresi."""
        return x / np.sqrt((x * x).mean(-1, keepdims=True) + self.eps) * self.w[name + ".weight"]

    def rope(self, x, layer):
        """Codifica la posizione ruotando coppie di componenti di Q e K di un angolo proporzionale alla posizione."""
        T, d = x.shape[1], self.d_head
        # gemma3: 5 layer locali ogni layer globale, con basi diverse
        base = self.base_local if self.arch == "gemma3" and layer % 6 != 5 else self.base
        freq = base ** (-np.arange(0, d, 2, dtype=np.float32) / d)
        if "rope_freqs.weight" in self.w:
            freq = freq / self.w["rope_freqs.weight"]
        angle = np.outer(np.arange(T, dtype=np.float32), freq)
        cos, sin = np.cos(angle), np.sin(angle)
        out = np.empty_like(x)
        # llama accoppia componenti adiacenti, gli altri la prima metà con la seconda
        a, b = (slice(0, None, 2), slice(1, None, 2)) if self.arch == "llama" else (slice(0, d // 2), slice(d // 2, None))
        out[..., a] = x[..., a] * cos - x[..., b] * sin
        out[..., b] = x[..., a] * sin + x[..., b] * cos
        return out

    def attention(self, x, l):
        T, p = len(x), f"blk.{l}.attn_"
        heads = lambda name, n: self.mul(p + name, x).reshape(T, n, self.d_head).transpose(1, 0, 2)
        q, k, v = heads("q", self.n_head), heads("k", self.n_kv), heads("v", self.n_kv)
        if p + "q_norm.weight" in self.w:  # qwen3, gemma3
            q, k = self.norm(q, p + "q_norm"), self.norm(k, p + "k_norm")
        q, k = self.rope(q, l), self.rope(k, l)
        rep = self.n_head // self.n_kv  # grouped-query attention: più query condividono la stessa K/V
        k, v = k.repeat(rep, 0), v.repeat(rep, 0)
        scores = q @ k.transpose(0, 2, 1) / math.sqrt(self.d_head)
        scores += np.triu(np.full((T, T), -np.inf, np.float32), 1)  # nessuno guarda il futuro
        weights = softmax(scores)
        return self.mul(p + "output", (weights @ v).transpose(1, 0, 2).reshape(T, -1)), weights

    def ffn(self, x, l):
        p = f"blk.{l}.ffn_"
        gate = self.mul(p + "gate", x)
        if self.arch == "gemma3":
            gate = 0.5 * gate * (1 + np.tanh(math.sqrt(2 / math.pi) * (gate + 0.044715 * gate**3)))  # GELU
        else:
            gate = gate / (1 + np.exp(-np.clip(gate, -80, 80)))  # SiLU
        return self.mul(p + "down", gate * self.mul(p + "up", x))

    def head(self, x):
        out = "output" if "output.weight" in self.w else "token_embd"  # spesso la matrice è condivisa
        return softmax(self.mul(out, self.norm(x, "output_norm")))

    @np.errstate(all="ignore")  # matmul alza falsi flag FP su Apple Silicon; la verifica vera è isfinite in fondo
    def forward(self, ids):
        # attenzione: np.sqrt(int) è float64 e promuoverebbe tutto a doppia precisione (molto più lento): si usa math.sqrt
        x = self.w["token_embd.weight"][ids]
        if self.arch == "gemma3":
            x = x * math.sqrt(self.n_embd)
        attn, lens, contrib = [], [self.lens(x)], []
        size = lambda v: float(np.linalg.norm(v[-1]))
        for l in range(self.n_layer):
            a, weights = self.attention(self.norm(x, f"blk.{l}.attn_norm"), l)
            if self.arch == "gemma3":
                a = self.norm(a, f"blk.{l}.post_attention_norm")
            before = size(x)
            x = x + a
            f = self.ffn(self.norm(x, f"blk.{l}.ffn_norm"), l)
            if self.arch == "gemma3":
                f = self.norm(f, f"blk.{l}.post_ffw_norm")
            contrib.append({"residual": before, "attn": size(a), "ffn": size(f)})
            x = x + f
            attn.append(weights)
            lens.append(self.lens(x))
        probs = self.head(x[-1:])[0]
        if not np.isfinite(probs).all():
            raise ValueError("NaN/Inf")
        return {"attn": np.stack(attn), "lens": lens, "contrib": contrib, "probs": probs}

    def lens(self, x):
        """Logit lens: cosa predirebbe il modello se si fermasse qui?"""
        p = self.head(x)
        best = p.argmax(-1)
        return [{"piece": piece(self.meta, int(i)), "p": round(float(p[t, i]), 4)} for t, i in enumerate(best)]


def group_of(name):
    """blk.3.ffn_down.weight -> ffn_down; serve per aggregare i tensori per ruolo."""
    return re.sub(r"^blk\.\d+\.|\.(weight|bias)$", "", name)
