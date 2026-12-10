"""Small deterministic word-boundary BPE; no external tokenizer dependency."""
from collections import Counter
from functools import lru_cache
import re
import string

SPECIAL = ['<bos>', '<user>', '<assistant>', '<eos>']
ALPHABET = list(string.ascii_lowercase + string.digits + string.punctuation + ' ')
BOS, USER, ASSISTANT, EOS = range(4)
PATTERN = re.compile(r' ?[a-z0-9]+| ?[^a-z0-9 ]| +')


def merge(seq, pair, new):
    out=[]; i=0
    while i<len(seq):
        if i+1<len(seq) and (seq[i],seq[i+1])==pair:
            out.append(new); i+=2
        else:
            out.append(seq[i]); i+=1
    return tuple(out)


class DialogueTokenizer:
    def __init__(self, vocab, merges):
        self.vocab=list(vocab)
        self.merges=[tuple(m) for m in merges]
        self.chars={c:i+len(SPECIAL) for i,c in enumerate(ALPHABET)}
        self.ranks={tuple(pair):(i,len(SPECIAL)+len(ALPHABET)+i) for i,pair in enumerate(self.merges)}
        if self.vocab[:len(SPECIAL)+len(ALPHABET)] != SPECIAL+ALPHABET or len(self.vocab)!=len(SPECIAL)+len(ALPHABET)+len(self.merges):
            raise ValueError('Invalid BPE metadata')
        for i,(a,b) in enumerate(self.merges,len(SPECIAL)+len(ALPHABET)):
            if not (4<=a<i and 4<=b<i) or self.vocab[i]!=self.vocab[a]+self.vocab[b]:
                raise ValueError('Invalid BPE merge')

    @classmethod
    def train(cls, texts, size):
        vocab=SPECIAL+ALPHABET; merges=[]
        if size<len(vocab): raise ValueError('Vocabulary size too small')
        chars={c:i+len(SPECIAL) for i,c in enumerate(ALPHABET)}
        counts=Counter(piece for text in texts for piece in PATTERN.findall(text))
        words=Counter()
        for w,n in counts.items(): words[tuple(chars[c] for c in w)]+=n
        while len(vocab)<size:
            pairs=Counter()
            for w,n in words.items():
                for pair in zip(w,w[1:]): pairs[pair]+=n
            if not pairs: break
            pair,n=max(pairs.items(),key=lambda p:(p[1],-p[0][0],-p[0][1]))
            if n<2: break
            new=len(vocab); vocab.append(vocab[pair[0]]+vocab[pair[1]]); merges.append(pair)
            updated=Counter()
            for w,n in words.items(): updated[merge(w,pair,new)]+=n
            words=updated
            if len(vocab)%128==0: print(f'BPE: {len(vocab)}/{size}',flush=True)
        return cls(vocab,merges)

    @lru_cache(maxsize=65536)
    def piece(self, word):
        seq=tuple(self.chars[c] for c in word)
        while len(seq)>1:
            candidates=[self.ranks[p] for p in zip(seq,seq[1:]) if p in self.ranks]
            if not candidates: break
            _,new=min(candidates)
            pair=self.merges[new-len(SPECIAL)-len(ALPHABET)]
            seq=merge(seq,pair,new)
        return seq

    def encode(self,text):
        if any(c not in self.chars for c in text): raise ValueError('Unsupported character; normalize first')
        return [i for w in PATTERN.findall(text) for i in self.piece(w)]

    def decode(self,ids):
        return ''.join(self.vocab[i] for i in ids if i>=4)

    def metadata(self): return dict(vocab=self.vocab,merges=self.merges)
