import argparse,json
from pathlib import Path
from docx import Document
from docx.shared import Cm,Pt,RGBColor

def main():
    p=argparse.ArgumentParser(); p.add_argument('--metrics',default='results/smoke-ddp/metrics.json'); p.add_argument('--date',default='da confermare'); a=p.parse_args(); m=json.loads(Path(a.metrics).read_text()); d=Document(); s=d.sections[0]; s.page_width=Cm(21); s.page_height=Cm(29.7); s.top_margin=s.bottom_margin=Cm(1.7); s.left_margin=s.right_margin=Cm(2)
    normal=d.styles['Normal']; normal.font.name='Calibri'; normal.font.size=Pt(11); normal.paragraph_format.space_after=Pt(6)
    d.core_properties.author='Matteo Mumoli'; d.core_properties.title='Distributed NER Pipeline'
    d.add_paragraph('UNIVERSITÀ TELEMATICA SAN RAFFAELE ROMA  |  LM-32').runs[0].font.color.rgb=RGBColor.from_string('31546B')
    d.add_heading('Distributed NER Pipeline',0); d.add_paragraph('Matteo Mumoli · Intelligenza Artificiale Scalabile · 0322509INGINF05II\nProva intermedia: '+a.date)
    if m['dataset']!='CoNLL-2003': d.add_paragraph('BOZZA DI COLLAUDO — non pronta per la consegna.').runs[0].bold=True
    def section(h,t):
        d.add_heading(h,2); d.add_paragraph(t)
    section('Obiettivo e dati','Propongo un sistema di Named Entity Recognition per individuare persone, organizzazioni, luoghi e altre entità in testi inglesi. Utilizzo CoNLL-2003 con split ufficiali e vocabolario costruito soltanto sul training. Addestro da zero una BiLSTM-CRF con embedding casuali, AdamW e seed 42; seleziono il checkpoint tramite F1 di validazione.')
    section('Architettura e pattern','Introduco il Batching Pattern con mini-batch e padding dinamico; applico lo Sharding Pattern con DistributedSampler e la Collective Communication con PyTorch DDP per sincronizzare i gradienti. Uso Fan-out/Fan-in per codificare partizioni indipendenti e ricomporle in ordine. Docker Compose definisce un ambiente riproducibile con due rank CPU. I riferimenti didattici sono le lezioni 004, 005, 008 e 014.')
    t=m['test']; label='Collaudo sintetico (non CoNLL-2003)' if m['dataset']!='CoNLL-2003' else 'Valutazione CoNLL-2003'; section('Valutazione',f"{label}: {m['world_size']} processi, {m['epochs']} epoche, batch globale {m['global_batch']}; split {m['split_sizes']}. Precision {t['precision']:.3f}, recall {t['recall']:.3f}, F1 micro per entità {t['f1']:.3f}. Tempo training e validazione: {m['training_validation_seconds']:.2f} s. " + ('Il download del corpus reale non è stato possibile nell’ambiente di collaudo; le metriche non rappresentano le prestazioni sul task reale.' if m['dataset']!='CoNLL-2003' else 'La valutazione usa match esatto di confini e tipo; aggrego i conteggi globali prima di calcolare F1.'))
    section('Complessità e limiti','Il progetto mira a coprire task complesso, dati reali, multiprocesso, containerizzazione e pattern. Il training multiprocesso è stato collaudato su CPU; il container non è stato verificato nell’ambiente di sviluppo. L’overhead di sincronizzazione può limitare lo speedup. Il codice è previsto in archivio ZIP separato.')
    section('Trasparenza e fonti','ChatGPT è stato utilizzato per supportare progettazione, codice, test e stesura della relazione. Il materiale deve essere verificato e compreso prima della consegna. Fonti: dispense del corso; CoNLL-2003 (aclanthology.org/W03-0419/); documentazione PyTorch DDP.')
    d.save('Relazione_Matteo_Mumoli_0322509INGINF05II.docx')
if __name__=='__main__': main()
