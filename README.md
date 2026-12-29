# Inference Anatomy

**Come un modello GGUF genera testo, e quanto si può comprimere prima che cambi.**

App web locale per studiare l'inferenza sui modelli che hai già in [Ollama](https://ollama.com): che cosa c'è nel file, che cosa succede layer per layer, e quale quantizzazione è più veloce a parità di qualità. Testi e modelli restano sul computer. L'interfaccia è in italiano e in inglese: si cambia col pulsante in alto a destra. Sorella di LLM Anatomy e JEPA Anatomy.

![Il laboratorio: undici varianti di Llama 3.2 1B confrontate per velocità e perdita di qualità](img/laboratorio.png)

## Che cosa serve

- macOS (provata su un Mac con chip Apple)
- Python 3.10 o successivo
- Ollama
- llama.cpp: `brew install llama.cpp`

## 1. Scarica un modello

```bash
ollama pull llama3.2:1b-instruct-fp16
```

È quello consigliato: piccolo, noto e a 16 bit, quindi un buon riferimento per misurare la perdita. Altri adatti, tutti GGUF a 16 bit:

| Modello | Download | Perché |
|---|---|---|
| `qwen3:0.6b-fp16` | 1,5 GB | Il più leggero |
| `gemma3:1b-it-fp16` | 2,0 GB | Un'architettura un po' diversa |
| `qwen3:1.7b-fp16` | 4,1 GB | Una via di mezzo |
| `llama3.2:3b-instruct-fp16` | 6,4 GB | Per vedere se un modello più grande tollera meglio pochi bit |

## 2. Avvia l'app

```bash
bash start.command
```

Il primo avvio prepara l'ambiente Python e scarica circa 5 MB di testo per le misure. Poi si apre http://localhost:8765. Per usare un'altra porta: `bash start.command 8775`. Per chiudere: `Ctrl+C`.

## 3. Le schede

| Scheda | Che cosa mostra |
|---|---|
| **Il file GGUF** | La mappa del file in scala, i tensori con il loro formato, i metadati |
| **Dal prompt al token** | Token, attention, previsione a ogni layer e contributo dei layer, calcolati in numpy sui pesi veri e confrontati con llama.cpp |
| **La generazione** | Le alternative di ogni token, l'effetto di temperatura, top-k e top-p, la velocità di lettura e scrittura, la memoria della KV cache |
| **Laboratorio** | Crea le varianti quantizzate, ne misura velocità e fedeltà e indica la più veloce entro la perdita che accetti |
| **Sensibilità** | Quali gruppi di tensori sopportano meno bit |
| **Microscopio** | Che cosa succede ai singoli pesi al variare di bit e blocchi |

I nomi dei formati sottolineati con i puntini hanno una spiegazione: passaci sopra il mouse o raggiungili col tasto Tab.

## Un esempio: Llama 3.2 1B

Misure su un Apple M5 Pro con 64 GB, a partire dal file F16 (2,47 GB, 47,9 token/s):

| Variante | Dimensione | Velocità | Divergenza KL | Stesso primo token |
|---|---|---|---|---|
| Q8_0 | 1,31 GB | 1,24× | 0,0005 | 98,8% |
| Q6_K | 1,01 GB | 1,90× | 0,0053 | 96,2% |
| Q5_K_M + imatrix | 904 MB | 1,74× | 0,0103 | 94,7% |
| **Q4_K_M + imatrix** | **800 MB** | **2,04×** | **0,0317** | **90,6%** |
| Q4_0 | 763 MB | 2,37× | 0,1239 | 82,4% |
| Q3_K_M + imatrix | 683 MB | 2,02× | 0,0964 | 84,6% |
| Q2_K | 573 MB | 2,32× | 0,8770 | 54,7% |

- **Per restare molto vicini all'originale:** Q6_K, quasi il doppio della velocità con una perdita minima.
- **Per il miglior compromesso:** Q4_K_M con imatrix.
- **Sotto i 4 bit non conviene:** Q3_K_M perde fedeltà e non è più veloce di Q4_K_M.
- **Più piccolo non vuol dire sempre più veloce:** Q5_K_M occupa meno di Q6_K, ma qui è più lento.

## Come si misura

- **Velocità:** `llama-bench`, 512 token in lettura e 128 in scrittura, media di 5 ripetizioni. Il guadagno è rispetto all'originale misurato nella stessa sessione.
- **Fedeltà:** `llama-perplexity` confronta le probabilità della variante con quelle dell'originale su 16 blocchi da 512 token di WikiText-2. La *divergenza KL* è zero se sono identiche; *stesso primo token* dice quanto spesso coincide la scelta più probabile.
- **imatrix:** la matrice di importanza è calcolata su una parte diversa di WikiText-2, così il testo di prova resta nuovo.
- **Scelta:** vince la variante più veloce entro il limite; se la differenza di velocità è nel rumore, vince la più fedele. Il limite iniziale di 0,05 è una convenzione dell'app: spostalo secondo le tue esigenze.

Le varianti vengono cancellate dopo la misura. Il Laboratorio mostra i comandi per ricreare quella scelta e aggiungerla a Ollama.

## Limiti

- **Solo GGUF.** I modelli che Ollama salva in safetensors compaiono nel menu, ma non si possono scegliere.
- **Dal prompt al token** supporta le architetture llama, qwen3 e gemma3, con prompt fino a 48 token, e usa circa 4 GB di RAM per miliardo di parametri.
- **La perdita è relativa al file di partenza.** Se è già a 4 bit, la prova dice poco.
- **La qualità è misurata su testo enciclopedico in inglese.** Per un altro uso sostituisci `data/eval.txt` e `data/calibration.txt` con testi tuoi, diversi tra loro, poi cancella `data/results` e `data/imatrix-*`.
- **Le velocità dipendono dal computer** e da che cos'altro è in esecuzione.

## Problemi comuni

| Problema | Soluzione |
|---|---|
| "La porta 8765 è occupata" | L'app forse è già aperta. Altrimenti usa un'altra porta: `bash start.command 8775` |
| "Un'altra operazione è in corso" | Il Laboratorio sta misurando: aspetta o premi Interrompi |
| Un modello non si può scegliere | Non è in GGUF: cerca su ollama.com un tag `fp16`, `q8_0` o `gguf` |
| `data` occupa molto spazio | Puoi cancellare `data/f16`: contiene copie a 16 bit che l'app ricrea quando servono |

## Il codice

- `engine.py`: lettura del GGUF e transformer in numpy, scritto per essere letto.
- `server.py`: server locale, uso degli strumenti di llama.cpp e laboratorio.
- `web/`: la pagina. Ogni testo è scritto nelle due lingue affiancate: `tx(italiano, inglese)`.
- `test_app.py`: con l'app avviata, `.venv/bin/python test_app.py` controlla che il calcolo in numpy dia le stesse probabilità di llama.cpp.

## Licenza

[MIT](LICENSE)
