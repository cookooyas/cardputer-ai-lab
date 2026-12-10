"""Offline fixture checks, using the real tokenizer and trainer function contracts."""
import ast
import sys
import hashlib
import json
import math
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dialogue_tokenizer import DialogueTokenizer, ALPHABET, SPECIAL, BOS, USER, ASSISTANT, EOS
import evaluate_dialogue as e


class ToyModel:
    context_size=128
    parameter_count=0
    def __init__(self,tok): self.tok=tok; self.vocab_size=len(tok.vocab)
    def forward(self,ids):
        return np.zeros((len(ids),self.vocab_size))


class TestEvaluation(unittest.TestCase):
    def setUp(self):
        self.tok=DialogueTokenizer(SPECIAL+ALPHABET,[])
        self.dialogs=[[('cat','yes')],[('dog','no')],[('sun','hot')],[('longer','other')]]

    def test_exact_and_repeat(self):
        self.assertTrue(e.exact_match(' Blue. ',['blue']))
        self.assertFalse(e.exact_match('blue is wrong',['blue']))
        self.assertFalse(e.exact_match('not blue',['blue']))
        self.assertIsNone(e.exact_match('anything',None))
        self.assertEqual(e.repeat_ratio([1,2]),0)
        self.assertEqual(e.repeat_ratio([1,2,3,1,2,3]),.25)

    def test_pair_positions(self):
        pairs,n=e.matched_pairs(self.dialogs,self.tok,128,200,42)
        self.assertEqual(n,3)
        self.assertEqual(pairs,e.matched_pairs(self.dialogs,self.tok,128,200,42)[0])
        for row,donor in pairs:
            self.assertEqual(len(row[3]),len(donor[3]))
            self.assertNotEqual(row[3],donor[3]); self.assertNotEqual(row[4],donor[4])
        result,_=e.ablation(ToyModel(self.tok),self.tok,self.dialogs,200,42)
        self.assertAlmostEqual(result['delta_loss'],0)
        self.assertAlmostEqual(result['normal_loss'],math.log(len(self.tok.vocab)))

    def test_conditioning_and_first_token_alignment(self):
        tok=self.tok
        class Conditioned(ToyModel):
            def forward(self,ids):
                z=super().forward(ids)
                marker=list(ids).index(ASSISTANT)
                if list(ids)[2:marker]==tok.encode('cat'):
                    z[marker,tok.encode('y')[0]]=5
                return z
        a=tok.encode('yes')+[EOS]; model=Conditioned(tok)
        normal=e.answer_nll(model,tok.encode('cat'),a)
        wrong=e.answer_nll(model,tok.encode('dog'),a)
        self.assertGreater(wrong[0]-normal[0],0)
        np.testing.assert_allclose(wrong[1:],normal[1:])

    def test_actual_trainer_functions(self):
        # Reference-model modules are not needed for these pure inference functions.
        tree=ast.parse((Path(__file__).resolve().parents[1]/'train_dialogue_v3.py').read_text(encoding='utf-8'))
        nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('examples','evaluate','reply')]
        scope=dict(np=np,math=math,BOS=BOS,USER=USER,ASSISTANT=ASSISTANT,EOS=EOS)
        exec(compile(ast.Module(body=nodes,type_ignores=[]),'<trainer-contract>','exec'),scope)
        model=ToyModel(self.tok)
        ex,skipped=scope['examples'](self.dialogs,self.tok,128)
        self.assertEqual(skipped,0)
        self.assertAlmostEqual(scope['evaluate'](model,ex)['loss'],math.log(len(self.tok.vocab)))
        rows=e.generate_cases(model,self.tok,scope['reply'],32,0,42)
        self.assertEqual(len(rows),32)
        self.assertTrue(all(r['eos'] and r['empty'] for r in rows))
        summary=e.generation_summary(rows)
        self.assertEqual(summary['all']['closed_cases'],16)
        self.assertEqual(summary['all']['exact_matches'],0)
        self.assertEqual(summary['recall']['closed_cases'],6)
        self.assertIsNone(summary['daily']['exact_match_rate'])
        with self.assertRaisesRegex(ValueError,'Recall history would be dropped'):
            e.generate_cases(model,self.tok,scope['reply'],128,0,42)

    def test_manifest_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            e.write_json(p/'tokenizer.json',self.tok.metadata())
            (p/'validation.jsonl').write_text('\n'.join(json.dumps({'turns':d}) for d in self.dialogs),encoding='utf-8')
            e.write_json(p/'metadata.json',{'splits':{'validation':{'sha256':e.sha(p/'validation.jsonl'),'turns':4}},'tokenizer_sha256':e.sha(p/'tokenizer.json')})
            d,_=e.load_validation(p,self.tok)
            self.assertEqual(d,self.dialogs)
            (p/'validation.jsonl').write_text('changed',encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'checksum'):
                e.load_validation(p,self.tok)

if __name__=='__main__': unittest.main(verbosity=2)
