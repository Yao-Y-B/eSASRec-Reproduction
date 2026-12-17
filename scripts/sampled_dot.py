"""Memory-bound 0.13.0 dot product for SASRec Sampled Softmax; no change to sampling or loss."""
import torch
from rectools.models.nn.transformers.similarity import DistanceSimilarityModule
from rectools.models.nn.transformers.lightning import TransformerLightningModule
original = DistanceSimilarityModule._get_pos_neg_logits
ROWS = 2048

class SampledDot(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, items, ids):
        # Dot products in tiles, retain only the exact candidate IDs (including repeats).
        ctx.save_for_backward(x,items,ids)
        return torch.cat([(u @ items.T).gather(1,j) for u,j in zip(x.split(ROWS),ids.split(ROWS))])
    @staticmethod
    def backward(ctx, grad):
        x,items,ids=ctx.saved_tensors
        dx=torch.empty_like(x)
        di=torch.zeros_like(items)
        for a in range(0,len(x),ROWS):
            b=slice(a,a+ROWS)
            # Accumulate multiplicity when the same item was sampled twice.
            g=x.new_zeros((len(x[b]),len(items)))
            g.scatter_add_(1,ids[b],grad[b])
            torch.mm(g,items,out=dx[b])
            di.addmm_(g.T,x[b])
            del g
        return dx,di,None

def tiled(self,s,i,j):
    if j.shape[-1]<=2:
        return original(self,s,i,j)
    if j.shape[1]==1:
        # Validation computes the loss on the last position only.
        s=s[:,-1:,:]
    assert j.shape[:2]==s.shape[:2]
    flat=j.flatten(0,1)
    valid=(flat[:,0]!=0).nonzero(as_tuple=True)[0]  # y=0 is ignored by SASRec
    logits=SampledDot.apply(s.flatten(0,1).index_select(0,valid),i,flat.index_select(0,valid))
    return s.new_zeros(flat.shape).index_copy(0,valid,logits).view(j.shape)

def check():
    # Compare original RecTools and tiled on actual device, padded and repeated indices.
    torch.manual_seed(32)
    s=torch.randn((3,8,256),device='cuda',requires_grad=True)
    i=torch.randn((1200,256),device='cuda',requires_grad=True)
    j=torch.randint(1,len(i),(3,8,257),device='cuda')
    j[0,:3,0]=0
    j[:,:,2]=j[:,:,3]
    y=j[:,:,0]; w=(y!=0).float()
    def get(fn):
        v=fn(None,s,i,j)
        values=v[y!=0].detach()
        loss=TransformerLightningModule._calc_sampled_softmax_loss(TransformerLightningModule,v,y,w)
        return [values,loss.detach(),*torch.autograd.grad(loss,(s,i))]
    reference,actual=get(original),get(tiled)
    errors={}
    for key,a,b in zip(['logits','loss','session_grad','item_grad'],reference,actual):
        errors[key]=(a-b).abs().max().item()
        torch.testing.assert_close(a,b,atol=1e-4,rtol=1e-4)
    val=j[:,-1:]
    torch.testing.assert_close(original(None,s,i,val)[:,-1:],tiled(None,s,i,val),atol=1e-4,rtol=1e-4)
    return errors

def install():
    DistanceSimilarityModule._get_pos_neg_logits=tiled

