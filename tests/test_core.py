import unittest,torch
from ner.data import collate,encode,vocabulary
from ner.model import Tagger
from ner.metrics import spans,counts,scores
class Core(unittest.TestCase):
    def test_spans(self):
        self.assertEqual(spans([1,2,0,5]),{(0,2,'PER'),(3,4,'LOC')})
        self.assertEqual(scores(*counts([1,2],[1,2]))['f1'],1)
    def test_padding_and_gradient(self):
        x,y=collate([([2,3],[1,0]),([4],[5])]); m=Tagger(5); loss=m(x,y); loss.backward()
        self.assertTrue(torch.isfinite(loss)); self.assertIsNotNone(m.transitions.grad); self.assertEqual(list(map(len,m.decode(x))),[2,1])
    def test_fan(self):
        rows=[(['a','b'],[0,1]),(['a'],[0])]; v=vocabulary(rows); self.assertEqual(encode(rows,v,1),encode(rows,v,2))
if __name__=='__main__': unittest.main()
