"""Offline fixture tests. No public dataset downloads or checkpoints modified."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import random
import tempfile
import unittest
import numpy as np
from dialogue_tokenizer import DialogueTokenizer, BOS, USER, ASSISTANT, EOS
from prepare_dialogue_data import normalize
import prepare_dialogue_v3 as p


class TestData(unittest.TestCase):
    def test_adapters(self):
        self.assertEqual(p.soda_pairs({'dialogue':['hi','hello','how are you?','fine.'], 'speakers':['a','b','a','b']}), [('hi','hello'),('how are you?','fine.')])
        self.assertIsNone(p.soda_pairs({'dialogue':['a','b','c'], 'speakers':['x','y','z']}))
        self.assertEqual(p.everyday_pairs({'messages':[{'role':'user','content':'hello'}, {'role':'assistant','content':'hi'}]}), [('hello','hi')])
        self.assertIsNone(p.everyday_pairs({'messages':[{'role':'system','content':'instruction'},{'role':'assistant','content':'hi'}]}))

    def test_group_dedup_and_no_stitch(self):
        pool=p.Pool()
        self.assertEqual(pool.add('test','local','held','test',[('hello','hi')],1),1)
        self.assertEqual(pool.add('train','local','held','train',[('new','reply')],1),0)
        self.assertEqual(pool.add('train','local','other','train',[('Hello!','Hi.')],1),0)
        pool.add('train','soda','g','o',[('first','answer'),('https://example.com','bad'),('last','another answer')],3)
        self.assertEqual([r.turns for r in pool.data['train']['soda']], [[('first','answer')],[('last','another answer')]])

    def test_split_and_trainer_contract(self):
        pool=p.Pool()
        for split in p.SPLITS:
            for i in range(18):
                pool.add(split,'soda',f'{split}:{i}',f'{split}:{i}',[(f'{split} question {i}?',f'{split} answer {i}.')],1)
        # One overlong pair must fail token-fit (no artificial EOS).
        pool.add('train','soda','long','long',[(' '.join(['rare']*40),' '.join(['word']*40))],1)
        tok=DialogueTokenizer.train((x for r in pool.data['train']['soda'] for pair in r.turns for x in pair),128)
        with tempfile.TemporaryDirectory() as temp:
            args=argparse.Namespace(train=10,validation=4,test=4,context=32,seed=42,output=Path(temp)/'out')
            selected=p.select(pool,tok,args)
            p.verify_and_write(selected,tok,args,{},pool.stats)
            # Execute the actual unmodified data-reader and example-builder functions
            # from the delivered trainer, independently of missing reference model files.
            tree=ast.parse(Path(__file__).with_name('train_dialogue_v3.py').read_text(encoding='utf-8'))
            functions=[node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name in ('read_data','examples')]
            scope=dict(json=json,hashlib=hashlib,normalize=normalize,np=np,BOS=BOS,USER=USER,ASSISTANT=ASSISTANT,EOS=EOS)
            exec(compile(ast.Module(body=functions,type_ignores=[]),'<trainer-contract>','exec'),scope)
            data,hashes=scope['read_data'](args.output)
            for name,n in [('train',10),('validation',4),('test',4)]:
                ex,skipped=scope['examples'](data[name],tok,32)
                self.assertEqual((len(ex),skipped),(n,0))
                self.assertTrue(all(len(x)<=32 and len(x)==len(y) and int(y[-1])==EOS and bool(a[-1]) for x,y,f,a in ex))
            meta=json.loads((args.output/'metadata.json').read_text())
            self.assertEqual(meta['splits']['train']['sha256'],hashes['train'])
            self.assertGreater(meta['filter_counts']['train/soda/token_length'],0)
            with self.assertRaises(FileExistsError): p.verify_and_write(selected,tok,args,{},pool.stats)


if __name__=='__main__': unittest.main()
