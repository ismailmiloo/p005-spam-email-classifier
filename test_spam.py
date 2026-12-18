import unittest
import json
from pathlib import Path

class SpamTests(unittest.TestCase):
    def test_bad_training_rows_and_holdout_overlap_rejected(self):
        from spam import train, evaluate, predict
        fixture=json.loads(Path(__file__).with_name('mail-fixture.json').read_text())
        for rows in (fixture['train']+[fixture['train'][0]], [], [fixture['train'][0]], [dict(r,label='other') for r in fixture['train']]):
            with self.assertRaises(ValueError): train(rows)
        model=train(fixture['train'])
        with self.assertRaises(ValueError): evaluate(model,fixture['train'])
        with self.assertRaises(ValueError): evaluate(model,[])
        for text in ('', None, 'x'*20001):
            with self.assertRaises(ValueError): predict(model,text)
        self.assertEqual('review',predict(model,'zyxquasar')['label'])
        result=evaluate(model,[{'id':'unseen','label':'ham','text':'zyxquasar'}])
        self.assertEqual(0,result['coverage'])
        self.assertEqual(0,result['macro_f1'])

    def test_train_holdout_metrics_and_no_vocabulary_leakage(self):
        self.assertTrue(Path(__file__).with_name('spam.py').exists(), 'trained spam classifier missing')
        from spam import train, evaluate, predict
        fixture=json.loads(Path(__file__).with_name('mail-fixture.json').read_text())
        model=train(fixture['train'])
        self.assertNotIn('quasarholdout',model['vocabulary'])
        result=evaluate(model,fixture['test'])
        self.assertEqual(0,result['false_positives'])
        self.assertGreaterEqual(result['macro_f1'],0.80)
        self.assertEqual('spam',predict(model,'claim your free cash prize')['label'])
        self.assertEqual('ham',predict(model,'project meeting agenda tomorrow')['label'])
