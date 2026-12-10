import json
from pathlib import Path
import tempfile
import unittest
import quick_dialogue as q
from dialogue_tokenizer import DialogueTokenizer, SPECIAL, ALPHABET

class QuickTests(unittest.TestCase):
    def test_params_and_quotas(self):
        self.assertEqual(q.parameter_count(32,64,2,1024),83392)
        self.assertEqual(q.parameter_count(128,256,4,1024),791040)
        counts={'soda':83567,'everyday':36000,'local':433}
        self.assertEqual(sum(q.quotas(counts,12650).values()),12650)
        self.assertEqual(q.quotas(counts,12650)['everyday'],3795)

    def test_build_and_verify(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); src=root/'v3'; src.mkdir(); out=root/'quick'
            tok=DialogueTokenizer(SPECIAL+ALPHABET,[])
            q.write_json(src/'tokenizer.json',tok.metadata())
            m=dict(format='cardputer-dialogue-v3',context=128,vocab_size=len(tok.vocab),tokenizer_sha256=q.sha(src/'tokenizer.json'),splits={})
            for split,n in [('train',12),('validation',4),('test',4)]:
                rows=[dict(source='soda' if i%2==0 else 'everyday',group=f'{split}-{i}',turns=[[f'{split} {i} question','yes'],[f'{split} {i} follow up','no']]) for i in range(n//2)]
                path=src/(split+'.jsonl'); path.write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf-8')
                m['splits'][split]=dict(turns=n,sha256=q.sha(path))
            q.write_json(src/'metadata.json',m)
            a=q.prepare(src,out,7,42)
            self.assertEqual(a['splits']['train']['turns'],7)
            self.assertEqual(a,q.prepare(src,out,7,42))
            for name in ('validation.jsonl','test.jsonl','tokenizer.json'):
                self.assertEqual((src/name).read_bytes(),(out/name).read_bytes())
            with self.assertRaisesRegex(ValueError,'subset differs'): q.prepare(src,out,8,42)
            with self.assertRaisesRegex(ValueError,'independent'): q.prepare(src,src,7,42)
            (out/'train.jsonl').write_text('changed',encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'checksum'): q.prepare(src,out,7,42)

if __name__=='__main__': unittest.main(verbosity=2)
