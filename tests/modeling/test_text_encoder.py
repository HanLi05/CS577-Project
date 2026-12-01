import pytest
pytest.importorskip('sklearn')
from models.text_encoder import token_chunks

class Tokenizer:
    def encode(self,text,**kwargs):return [int(x) for x in text.split()]
    def num_special_tokens_to_add(self,pair=False):return 3 if pair else 2
    def build_inputs_with_special_tokens(self,q,a=None):return [101,*q,102] if a is None else [101,*q,102,*a,102]
    def create_token_type_ids_from_sequences(self,q,a):return [0]*(len(q)+2)+[1]*(len(a)+1)


def test_answer_chunks_preserve_every_token():
    ids=list(range(2000,3000));parts=token_chunks(Tokenizer(),'',' '.join(map(str,ids)),'answers')
    assert all(len(p['input_ids'])<=256 for p in parts)
    assert [v for p in parts for v in p['input_ids'][1:-1]]==ids


def test_long_qa_pairs_preserve_tokens_and_speaker_segments():
    q=list(range(1000,1200));a=list(range(2000,2600))
    parts=token_chunks(Tokenizer(),' '.join(map(str,q)),' '.join(map(str,a)),'qa')
    assert all(len(p['input_ids'])<=256 for p in parts)
    seen_q={v for p in parts for v,k in zip(p['input_ids'],p['token_type_ids']) if k==0 and v>=1000}
    seen_a={v for p in parts for v,k in zip(p['input_ids'],p['token_type_ids']) if k==1 and v>=2000}
    assert seen_q==set(q) and seen_a==set(a)
