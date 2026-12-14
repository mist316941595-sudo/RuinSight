"""S0 scores physical commands. Member and command tokens have no slot embedding."""
import torch
from torch import nn
import torch.nn.functional as F
from s0_features import MAX, MON, ACT, FIELD, BINS

WIDTH=128
INPUT=("hist","ids","mons","field","act","move","target","mask")


def linked(members, target):
    bank=F.pad(members[:,:6],(0,0,1,0))
    return bank.gather(1,target.unsqueeze(-1).expand(-1,-1,members.shape[-1]))


class Student(nn.Module):
    def __init__(self,arm):
        super().__init__()
        self.arm=arm
        self.norm=nn.LayerNorm(900,elementwise_affine=False)
        if arm=="linear":
            # Shared per-action regression, with context slopes for move, Tera and switch.
            self.command=nn.Linear(ACT+MON,1)
            self.slopes=nn.Linear(900+FIELD,3)
            self.value=nn.Linear(900+FIELD,3)
            return
        assert arm in ("local","full")
        self.embed=nn.Embedding(BINS,32,padding_idx=0)
        self.members=nn.Sequential(nn.Linear(MON+32*5,WIDTH),nn.LayerNorm(WIDTH),nn.SiLU())
        self.context=nn.Sequential(nn.Linear(900+FIELD,WIDTH),nn.LayerNorm(WIDTH),nn.SiLU())
        self.query=nn.Sequential(nn.Linear(ACT+32+WIDTH*2,WIDTH),nn.LayerNorm(WIDTH),nn.SiLU())
        if arm=="full":
            layer=nn.TransformerEncoderLayer(WIDTH,4,WIDTH*3,dropout=0.08,activation="gelu",
                                             norm_first=True,batch_first=True)
            self.encoder=nn.TransformerEncoder(layer,2,norm=nn.LayerNorm(WIDTH),enable_nested_tensor=False)
            for layer in self.encoder.layers:
                for p in layer.parameters():
                    if p.ndim>1:
                        nn.init.xavier_uniform_(p)
        else:
            self.encoder=nn.Sequential(nn.Linear(WIDTH,WIDTH*3),nn.GELU(),nn.Dropout(.08),
                                       nn.Linear(WIDTH*3,WIDTH),nn.LayerNorm(WIDTH))
        self.command=nn.Sequential(nn.Linear(WIDTH,64),nn.SiLU(),nn.Linear(64,1))
        self.value=nn.Sequential(nn.LayerNorm(WIDTH),nn.Linear(WIDTH,64),nn.SiLU(),nn.Linear(64,3))

    def forward(self,x,prior=True):
        a=x["act"]
        if not isinstance(prior,bool) or not prior:
            scale=prior if not isinstance(prior,bool) else 0.
            a=torch.cat((a[...,:-4],a[...,-4:]*scale),dim=2)
        mask=x["mask"]
        root=torch.cat((self.norm(x["hist"]),x["field"]),dim=1)
        if self.arm=="linear":
            kind=(a[...,0]*2+a[...,2]).long()
            q=self.command(torch.cat((a,linked(x["mons"],x["target"])),dim=2)).squeeze(-1)
            q=q+self.slopes(root).gather(1,kind)
        else:
            ids=self.embed(x["ids"])
            items=torch.cat((x["mons"],ids[:,:,:4].flatten(2),ids[:,:,4:].sum(2)*.5),dim=2)
            members=self.members(items)
            src=(members[:,:6]*x["mons"][:,:6,1:2]).sum(dim=1,keepdim=True)
            ctx=self.context(root).unsqueeze(1)
            command=self.query(torch.cat((a,self.embed(x["move"]),linked(members,x["target"]),
                                          src.expand(-1,MAX,-1)),dim=-1))
            if self.arm=="full":
                # Context, 12 unordered members, 13 possible physical commands.
                tokens=torch.cat((ctx,members,command),dim=1)
                pad=F.pad(~mask,(13,0),value=False)
                out=self.encoder(tokens,src_key_padding_mask=pad)
                root=out[:,0]
                command=out[:,13:]
            else:
                root=ctx[:,0]
                command=self.encoder(command+ctx)
            q=self.command(command).squeeze(-1)
        # A value measured under K is a diagnostic. It never steers actions or the policy trunk.
        return q.masked_fill(~mask,-1e4),self.value(root.detach())


def objective(model,x,keep):
    logits,wdl=model(x,keep)
    logp=F.log_softmax(logits,dim=1)
    best=logits.gather(1,x["label"][:,None]).squeeze(1)
    rivals=logits.scatter(1,x["label"][:,None],-1e4).amax(1)
    ranking=F.softplus(rivals-best)
    kl_ce=-(logp*x["soft"]).sum(1)
    choice=F.cross_entropy(logits,x["label"],reduction="none")
    loss_pi=((.8*choice+.2*kl_ce+.1*ranking)*x["policy_weight"]).mean()
    loss_v=(F.cross_entropy(wdl,x["wdl"],reduction="none",ignore_index=-1)*x["value_weight"]).mean()
    return loss_pi+.25*loss_v,loss_pi,loss_v
