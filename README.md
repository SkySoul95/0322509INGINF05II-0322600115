# Distributed NER Pipeline
**Matteo Mumoli · Università Telematica San Raffaele Roma · 0322509INGINF05II**

## Stato e requisiti
Prototipo da verificare prima della consegna. L'approvazione preventiva del docente e la data della prova non sono state confermate. Il dataset reale non era scaricabile nell'ambiente di collaudo; non confondo il modello sintetico incluso con quello finale. Docker non era disponibile per il test. Il codice e la relazione sono stati predisposti con assistenza ChatGPT; lo studente deve verificarli e comprenderli, come richiesto dalle specifiche.

## Installazione (CPU, Python 3.11)
```sh
python -m venv .venv
```
Windows PowerShell: `.venv\Scripts\Activate.ps1`; Linux/WSL: `source .venv/bin/activate`.
```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```
Su Windows consiglio WSL2 per il training distribuito. Per GPU NVIDIA installare la build CUDA di PyTorch compatibile con il driver al posto di quella CPU; su una sola GPU eseguire un solo rank con `--device cuda`. Non avviare due rank CUDA su una sola GPU.

## Addestramento effettivo su CoNLL-2003
```sh
python train.py --threads 2 --prep-workers 2 --out results/full-single
torchrun --standalone --nproc-per-node=2 train.py --threads 1 --prep-workers 2 --out results/full-ddp
python benchmark.py results/full-single/metrics.json results/full-ddp/metrics.json
python predict.py results/full-ddp/model.pt John works at Microsoft in London .
```
Il primo avvio richiede Internet per scaricare il dataset (Hugging Face, revisione fissata in `ner/data.py`). Non includo copie del corpus Reuters: consultare le condizioni di accesso e riutilizzo del dataset prima di scaricarlo. Non è necessario scaricare alcun modello pre-addestrato. I risultati si salvano in JSON e il checkpoint del migliore F1 di validazione in `model.pt`. La valutazione test avviene solo dopo la selezione. Per il report finale usare `python report.py --metrics results/full-ddp/metrics.json --date GG/MM/AAAA` (installare prima `python-docx`); esportare il DOCX in PDF con Word o LibreOffice e controllare che rimanga una pagina. Inserire data reale e link repository se disponibile; altrimenti inviare ZIP via email al docente.

## Docker
```sh
docker compose up --build --abort-on-container-exit --exit-code-from trainer
```
Il container esegue due processi Gloo sullo stesso host (non due nodi fisici). Cache dati e risultati persistono. Per benchmark equo eseguire entrambi i run nello stesso ambiente con pari CPU disponibili; l'esecuzione Docker predefinita usa 2 thread per rank, modificabili nel compose.

## Collaudo offline
```sh
python train.py --smoke --epochs 3 --threads 2 --prep-workers 1 --out results/smoke-single
torchrun --standalone --nproc-per-node=2 train.py --smoke --epochs 3 --threads 1 --prep-workers 1 --out results/smoke-ddp
python benchmark.py results/smoke-single/metrics.json results/smoke-ddp/metrics.json
```
I dati artificiali sono esplicitamente separati dai dati reali: servono soltanto per verificare il flusso di training. I risultati inclusi non misurano la generalizzazione su testi reali.

## Architettura e motivazioni (background accademico)
```
train / validation / test -> vocabolario (solo train)
        -> fan-out preprocessing -> fan-in ordinato
        -> shard per rank -> mini-batch -> BiLSTM + CRF
        -> DDP all-reduce dei gradienti -> AdamW
        -> valutazione per shard -> all-reduce dei conteggi
        -> checkpoint migliore su validation -> test -> metriche
```
- Lezione 004, Batching Pattern: uso batch globali da 32 frasi e padding dinamico. La BiLSTM ignora il padding con sequenze packed; la CRF maschera le posizioni non valide.
- Lezione 005, Sharding Pattern: uso DistributedSampler con seed ed epoca, shard disgiunti e drop_last per evitare duplicazioni e numero diverso di aggiornamenti. I campioni in coda esclusi cambiano con lo shuffle; in valutazione non scarto nulla.
- Lezione 008, Collective Communication: DDP replica il modello e sincronizza i gradienti; all_reduce aggrega anche TP, predetti e gold, non le F1 locali. Non assumo un algoritmo fisico ring specifico per Gloo.
- Lezione 014, Fan-out/Fan-in: divido il preprocessing in partizioni indipendenti, eseguite con ProcessPoolExecutor e ricomposte nell'ordine originario. Ogni rank prepara localmente una copia dei dati: non è uno storage sharded distribuito e può essere inefficiente per grandi corpus.
- Il modello usa embedding casuali, BiLSTM bidirezionale e CRF lineare con transizioni apprese; Viterbi decodifica la sequenza migliore. La CRF non impone vincoli BIO rigidi: gli I incoerenti vengono normalizzati nella metrica.
- Uso seed 42, AdamW, clipping del gradiente e F1 micro a livello di entità con match esatto di tipo e confini. Non garantisco identità bit per bit fra hardware.
- Il benchmark misura training + validazione, esclude caricamento, preprocessing, inizializzazione e test; speedup = T1/Tp, efficienza = speedup/p. Lo smoke test è troppo breve per conclusioni di scalabilità. Ripetere almeno tre volte sul corpus reale e riportare la mediana; overhead di sincronizzazione può rendere DDP più lento.

## Fonti
- CoNLL-2003: https://aclanthology.org/W03-0419/ 
- dataset https://huggingface.co/datasets/eriktks/conll2003 
- PyTorch DDP https://docs.pytorch.org/docs/stable/generated/torch.nn.parallel.DistributedDataParallel.html .
