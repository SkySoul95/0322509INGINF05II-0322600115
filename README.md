# Distributed NER Pipeline

Matteo Mumoli · Università Telematica San Raffaele Roma · 0322509INGINF05II

Elaborato di Named Entity Recognition: una BiLSTM-CRF riconosce persone,
organizzazioni, luoghi e altre entità in testi inglesi. Il progetto confronta
l'addestramento con un processo e con due processi PyTorch DDP sullo stesso host.

## Installazione

Usare Python 3.11 e un ambiente virtuale:

```sh
python -m venv .venv
```

Attivazione su PowerShell: `.venv\Scripts\Activate.ps1`.
Su Linux o WSL: `source .venv/bin/activate`.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Le dipendenze fornite sono per CPU. Per il training distribuito su Windows è
preferibile WSL2. Per usare GPU NVIDIA, installare una build CUDA di PyTorch
compatibile con il driver e aggiungere `--device cuda`: serve una GPU per processo.

## Addestramento e confronto

```sh
python train.py --threads 2 --prep-workers 2 --out results/full-single
torchrun --standalone --nproc-per-node=2 train.py --threads 1 --prep-workers 2 --out results/full-ddp
python benchmark.py results/full-single/metrics.json results/full-ddp/metrics.json
python predict.py results/full-ddp/model.pt John works at Microsoft in London .
```

Il primo avvio scarica CoNLL-2003 da Hugging Face, alla revisione fissata in
`ner/data.py`. Non servono modelli preaddestrati. Consultare le condizioni di
accesso e riutilizzo del corpus Reuters prima del download.

Ogni esecuzione salva `metrics.json` e `model.pt` nella cartella indicata da
`--out`. Il vocabolario usa solo il training; il checkpoint viene scelto sulla
F1 di validazione e valutato sul test alla fine. L'inferenza richiede parole e
punteggiatura separate da spazi.

Il benchmark controlla che dati, epoche, batch globale, ambiente e budget totale
di thread coincidano. Misura training e validazione, escludendo download,
preprocessing, inizializzazione e test finale. Calcola speedup = T1 / Tp ed
efficienza = speedup / processi. Ripetere almeno tre volte con cartelle di output
distinte e confrontare le mediane dei tempi. Due processi possono essere più lenti
di uno a causa delle comunicazioni.

## Struttura e scelte

- `ner/data.py`: caricamento, vocabolario, codifica e padding dei batch.
- `ner/model.py`: embedding casuali, BiLSTM e CRF con decodifica Viterbi.
- `ner/metrics.py`: precision, recall e F1 micro sulle entità.
- `train.py`: addestramento, validazione, checkpoint e valutazione finale.
- `predict.py`, `benchmark.py`, `report.py`: inferenza, confronto e relazione.
- `tests/test_core.py`: controlli su BIO, padding, gradienti e codifica parallela.

La BiLSTM ignora il padding anche nella direzione inversa. La CRF apprende i
punteggi di transizione senza vincoli BIO rigidi; nella metrica una I incoerente
apre una nuova entità. Un'entità è corretta se tipo e confini coincidono.

I pattern delle lezioni sono applicati così:

- **Batching (004):** batch globale da 32 frasi e padding alla lunghezza del batch.
- **Sharding (005):** DistributedSampler ripartisce il training; shuffle e seed
  dipendono dall'epoca. I batch incompleti vengono scartati per mantenere lo
  stesso numero di aggiornamenti fra processi.
- **Collective Communication (008):** DDP sincronizza i gradienti; all_reduce
  somma i conteggi delle entità prima del calcolo della F1. Validazione e test
  usano partizioni disgiunte senza scarti.
- **Fan-out/Fan-in (014):** ProcessPoolExecutor codifica partizioni indipendenti
  e ricompone le frasi nell'ordine iniziale.

Ogni processo mantiene una copia del corpus e del modello. Non si tratta di
storage distribuito né di un esperimento su più nodi. Il seed è 42; l'ottimizzatore
è AdamW con learning rate 0.003 e clipping del gradiente a 5. Il seed non
garantisce risultati identici fra hardware diversi.

## Docker

```sh
docker compose up --build --abort-on-container-exit --exit-code-from trainer
```

Il container avvia due processi CPU con Gloo. Cache del dataset e risultati
persistono nei volumi. La configurazione usa un thread per processo; il confronto
con la baseline deve avvenire nello stesso ambiente con due thread totali.

## Relazione

Dopo un addestramento su CoNLL-2003:

```sh
python -m pip install python-docx
python report.py --metrics results/full-ddp/metrics.json --date GG/MM/AAAA
```

Sostituire la data con quella effettiva. Esportare il DOCX in PDF con Word o
LibreOffice e verificare l'impaginazione richiesta. Risultati, checkpoint e
relazioni generate restano esclusi da Git. Non sono incluse metriche sperimentali:
vanno prodotte e controllate sul corpus reale prima della consegna.

ChatGPT ha fornito assistenza nella progettazione, nel codice e nella
documentazione. Il materiale deve essere verificato e compreso dallo studente.

## Fonti

- [CoNLL-2003](https://aclanthology.org/W03-0419/)
- [Dataset su Hugging Face](https://huggingface.co/datasets/eriktks/conll2003)
- [PyTorch DistributedDataParallel](https://docs.pytorch.org/docs/stable/generated/torch.nn.parallel.DistributedDataParallel.html)
