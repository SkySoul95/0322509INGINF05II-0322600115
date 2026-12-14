"""Genera una relazione breve usando le metriche ottenute su CoNLL-2003."""

import argparse
import json
from pathlib import Path

from docx import Document
from docx.shared import Cm, Pt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--metrics', default='results/full-ddp/metrics.json')
    parser.add_argument('--date', required=True, help='data effettiva della prova')
    parser.add_argument('--out', default='Relazione_Matteo_Mumoli_0322509INGINF05II.docx')
    args = parser.parse_args()
    metrics = json.loads(Path(args.metrics).read_text(encoding='utf-8'))
    if metrics['dataset'] != 'CoNLL-2003':
        parser.error('La relazione richiede metriche ottenute su CoNLL-2003')

    document = Document()
    page = document.sections[0]
    page.page_width = Cm(21)
    page.page_height = Cm(29.7)
    page.top_margin = page.bottom_margin = Cm(1.7)
    page.left_margin = page.right_margin = Cm(2)
    normal = document.styles['Normal']
    normal.font.name = 'Calibri'
    normal.font.size = Pt(11)
    normal.paragraph_format.space_after = Pt(6)
    document.core_properties.author = 'Matteo Mumoli'
    document.core_properties.title = 'Distributed NER Pipeline'

    def section(title, text):
        """Mantiene uniforme la struttura delle sezioni della relazione."""
        document.add_heading(title, 2)
        document.add_paragraph(text)

    document.add_paragraph('UNIVERSITÀ TELEMATICA SAN RAFFAELE ROMA | LM-32')
    document.add_heading('Distributed NER Pipeline', 0)
    document.add_paragraph(
        'Matteo Mumoli · Intelligenza Artificiale Scalabile · 0322509INGINF05II\n'
        f'Prova intermedia: {args.date}'
    )
    section('Obiettivo e dati', (
        'Il sistema individua persone, organizzazioni, luoghi e altre entità in testi inglesi. '
        'Utilizza CoNLL-2003 con split ufficiali e vocabolario costruito sul solo training. '
        'La BiLSTM-CRF viene addestrata da zero con embedding casuali, AdamW e seed 42. '
        'Il checkpoint viene selezionato tramite F1 di validazione.'
    ))
    section('Architettura e pattern', (
        'Il Batching Pattern usa mini-batch e padding dinamico; lo Sharding Pattern '
        'ripartisce il training con DistributedSampler. PyTorch DDP sincronizza i gradienti '
        'con comunicazioni collettive. Il preprocessing applica Fan-out/Fan-in a partizioni '
        'indipendenti, ricomposte in ordine. Docker Compose configura due processi CPU '
        'sullo stesso host. Riferimenti didattici: lezioni 004, 005, 008 e 014.'
    ))
    test = metrics['test']
    section('Valutazione', (
        f"CoNLL-2003: {metrics['world_size']} processi, {metrics['epochs']} epoche, "
        f"batch globale {metrics['global_batch']}; split {metrics['split_sizes']}. "
        f"Precision {test['precision']:.3f}, recall {test['recall']:.3f}, "
        f"F1 micro per entità {test['f1']:.3f}. "
        f"Training e validazione: {metrics['training_validation_seconds']:.2f} s. "
        'Il test viene valutato dopo la selezione del checkpoint. '
        'La metrica richiede confini e tipo esatti e viene calcolata sui conteggi globali.'
    ))
    section('Limiti', (
        'Ogni processo mantiene una copia del corpus e del modello. '
        'La CRF apprende le transizioni senza imporre vincoli BIO rigidi. '
        'Il costo della sincronizzazione può limitare lo speedup: il confronto richiede '
        'lo stesso budget di thread e più esecuzioni. Il solo tempo di un run '
        'non dimostra la scalabilità del sistema.'
    ))
    section('Trasparenza e fonti', (
        'ChatGPT è stato utilizzato come supporto per progettazione, codice, test e relazione. '
        'Il materiale richiede verifica e comprensione prima della consegna. '
        'Fonti: dispense del corso; CoNLL-2003 (aclanthology.org/W03-0419/); '
        'documentazione PyTorch DDP.'
    ))
    document.save(args.out)


if __name__ == '__main__':
    main()
