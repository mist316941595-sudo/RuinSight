"""Sliding attention adapter used by the offline evaluation harness."""
import torch
import torch.nn.functional as F
from amago.nets import transformer


class WindowAttention(transformer.SelfAttention):
    """PyTorch SDPA for the checkpoint's causal 96-step left window."""
    def forward(self,qkv,key_cache=None,val_cache=None,cache_seqlens=None):
        q,k,v=qkv.unbind(2)
        window=self.window
        if getattr(self,"online",None) is not None:
            ids,steps,total=self.online
            if not hasattr(self,"ring_k"):
                dims=(total,window+1,q.shape[2],q.shape[3])
                self.ring_k=q.new_zeros(dims); self.ring_v=q.new_zeros(dims)
            self.ring_k[ids,steps%(window+1)]=k[:,0]; self.ring_v[ids,steps%(window+1)]=v[:,0]
            k=self.ring_k[ids];v=self.ring_v[ids]
            mask=(torch.arange(window+1,device=q.device)[None,:]<=steps[:,None])[:,None,None,:]
        elif key_cache is not None:
            idx=torch.arange(q.shape[0],device=q.device)
            key_cache[idx,cache_seqlens]=k[:,0].to(key_cache.dtype)
            val_cache[idx,cache_seqlens]=v[:,0].to(val_cache.dtype)
            end=int(cache_seqlens.max().item())+1
            pos=torch.arange(end,device=q.device)[None,:]
            mask=((pos<=cache_seqlens[:,None]) & (pos>=cache_seqlens[:,None]-window))[:,None,None,:]
            k=torch.nan_to_num(key_cache[:,:end]).to(q.dtype)
            v=torch.nan_to_num(val_cache[:,:end]).to(q.dtype)
        else:
            pos=torch.arange(q.shape[1],device=q.device)
            distance=pos[:,None]-pos[None,:]
            mask=(distance>=0)&(distance<=window)
        out=F.scaled_dot_product_attention(q.transpose(1,2),k.transpose(1,2),v.transpose(1,2),attn_mask=mask)
        return out.transpose(1,2).contiguous()
