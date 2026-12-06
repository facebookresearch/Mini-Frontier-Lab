"""Original full-weight training objective for native and shared-band paths."""
from __future__ import annotations
import torch
from torch import nn
from loss import linear_cross_entropy, linear_token_nll, halting_loss


class TrainingModule(nn.Module):
    def __init__(self, model, *, loop=False, ce_chunk=128, halt_weight=.05, halt_gain=.01):
        super().__init__()
        self.model=model
        self.loop=bool(loop)
        self.ce_chunk=int(ce_chunk)
        self.halt_weight=float(halt_weight)
        self.halt_gain=float(halt_gain)

    @property
    def native_model(self):
        return self.model.base_model if self.loop else self.model

    @property
    def decoder_layers(self):
        return self.native_model.model.layers

    def forward(self,input_ids,attention_mask,labels,*,mode='off'):
        if mode not in ('off','deep'):
            raise ValueError('Training only supports rank-aligned off/deep modes')
        shallow=None;halt=None;aux=None
        if self.loop:
            result=self.model.forward_hidden(input_ids,attention_mask=attention_mask,
                mode=mode,need_shallow=(mode=='deep' and self.halt_weight>0),use_cache=False)
            hidden=result.hidden_states
            shallow=result.shallow_hidden
            halt=result.halt_logits
            aux=result.auxiliary_loss
        else:
            if mode!='off': raise ValueError('No-loop model cannot execute a deep mode')
            kw=dict(input_ids=input_ids,attention_mask=attention_mask,use_cache=False)
            is_moe=self.native_model.config.model_type=='qwen3_moe'
            if is_moe: kw['output_router_logits']=True
            result=self.native_model.model(**kw)
            hidden=result.last_hidden_state
            if is_moe:
                from transformers.models.qwen3_moe.modeling_qwen3_moe import load_balancing_loss_func
                aux=load_balancing_loss_func(result.router_logits,
                    self.native_model.config.num_experts,
                    self.native_model.config.num_experts_per_tok,attention_mask)
        targets=labels[:,1:].contiguous()
        loss,nll=linear_cross_entropy(hidden[:,:-1].contiguous(),self.native_model.lm_head.weight,
                                     targets,self.ce_chunk)
        bce=loss.new_zeros(());positive=loss.new_zeros((),dtype=torch.int64)
        if self.loop and mode=='deep' and self.halt_weight>0:
            if shallow is None or halt is None:
                raise ValueError('Deep training requires detached shallow states and continue logits')
            shallow_nll=linear_token_nll(shallow[:,:-1].contiguous(),
                self.native_model.lm_head.weight,targets,self.ce_chunk)
            bce,positive=halting_loss(halt[:,:-1],nll,shallow_nll,targets,self.halt_gain)
            loss=loss+self.halt_weight*bce
        elif self.loop:
            # Keep the small head graph-connected during aligned shallow
            # updates, so its absent gradient is a zero rather than a divergent
            # FSDP reduction graph. It contributes no LM/halter objective.
            loss=loss+sum(p.sum()*0 for p in self.model.continue_head.parameters())
        count=targets.ne(-100).sum()
        auxiliary=loss.new_zeros(()) if aux is None else torch.as_tensor(aux,device=loss.device)
        # The original loop wrapper returns a coefficient-weighted auxiliary
        # objective. Native HF's helper above returns the unweighted statistic.
        coeff=1.0 if self.loop else float(getattr(self.native_model.config,'router_aux_loss_coef',0.0))
        if coeff:
            loss=loss+coeff*auxiliary*count
        return {'loss_sum':loss,'nll_sum':nll.sum().detach(),'supervised_tokens':count.detach(),
                'halt_bce_sum':bce.detach(),'halt_positive_tokens':positive.detach(),
                'router_aux_loss':auxiliary.detach()}


def training_mode(loop_enabled: bool, optimizer_step: int, shallow_every: int=4):
    if optimizer_step<0 or shallow_every<1: raise ValueError('Invalid training-mode schedule')
    return 'off' if not loop_enabled or optimizer_step%shallow_every==0 else 'deep'
