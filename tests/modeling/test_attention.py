import pytest
pytest.importorskip('torch')
import torch
import pytest
pytest.importorskip('torch')
from models.attention import InterviewModel

def test_padding_has_zero_weight_and_does_not_change_prediction():
    torch.manual_seed(42);m=InterviewModel(6).eval()
    x=torch.randn(2,3,384);padding=torch.tensor([[False,False,False],[False,True,True]])
    stats=torch.randn(2,6)
    with torch.inference_mode():
        p,w=m(x,padding,stats,return_weights=True)
        extended=torch.cat([x,torch.randn(2,4,384)*1000],dim=1)
        mask=torch.cat([padding,torch.ones(2,4,dtype=torch.bool)],dim=1)
        q,v=m(extended,mask,stats,return_weights=True)
    assert torch.allclose(p,q,atol=1e-5)
    assert torch.all(w[padding]==0) and torch.all(v[mask]==0)
    assert torch.allclose(w.sum(1),torch.ones(2))

def test_attention_parameters_receive_gradients():
    torch.manual_seed(42);m=InterviewModel(6)
    p=m(torch.randn(3,4,384),torch.zeros(3,4,dtype=torch.bool),torch.randn(3,6))
    torch.nn.functional.mse_loss(p,torch.randn(3)).backward()
    assert m.encoder.layers[0].self_attn.in_proj_weight.grad.abs().sum()>0
    assert m.score[0].weight.grad.abs().sum()>0
    assert sum(p.numel() for p in m.parameters())<150000
