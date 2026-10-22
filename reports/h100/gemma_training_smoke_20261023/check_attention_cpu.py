"""Numerical regression check; persistent tiny models, no temporary-directory deletion."""
from pathlib import Path
import json
import torch
from transformers import AutoModelForCausalLM, Gemma2Config, Qwen3Config
from train.grpo import Trainer

torch.set_num_threads(2)
out=Path('/data/fd/zhangrunzhe/h100_results/gemma_p1_20261023')
out.mkdir(parents=True,exist_ok=True)
test_root=out/'cpu_checks'
test_root.mkdir(exist_ok=False)
gemma=Gemma2Config(vocab_size=128,hidden_size=32,intermediate_size=64,num_hidden_layers=2,
 num_attention_heads=2,num_key_value_heads=1,head_dim=16,max_position_embeddings=256,
 sliding_window=128,query_pre_attn_scalar=16,attn_logit_softcapping=.25,
 final_logit_softcapping=30.0,pad_token_id=0,eos_token_id=107)
torch.manual_seed(0)
model=AutoModelForCausalLM.from_config(gemma,attn_implementation='eager')
with torch.no_grad():
 for layer in model.model.layers:
  layer.self_attn.q_proj.weight.mul_(40)
  layer.self_attn.k_proj.weight.mul_(40)
model.save_pretrained(test_root/'gemma')
torch.manual_seed(0)
qwen=Qwen3Config(vocab_size=128,hidden_size=32,intermediate_size=64,num_hidden_layers=2,
 num_attention_heads=2,num_key_value_heads=1,head_dim=16,max_position_embeddings=256)
AutoModelForCausalLM.from_config(qwen).save_pretrained(test_root/'qwen')

batch=[([2,5,7,8],[9,11,107])]
ids=torch.tensor([batch[0][0]+batch[0][1]])
positions=torch.arange(len(batch[0][0])-1,len(ids[0])-1)
targets=torch.tensor(batch[0][1])
def direct(m):
 m.eval()
 with torch.no_grad():return m(ids).logits[0,positions].log_softmax(-1).gather(-1,targets[:,None]).squeeze(-1)

trainer=Trainer(str(test_root/'gemma'),tokenizer_path='/data/fd/zhangrunzhe/models/gemma-2-9b-it')
eager=AutoModelForCausalLM.from_pretrained(test_root/'gemma',attn_implementation='eager')
sdpa=AutoModelForCausalLM.from_pretrained(test_root/'gemma',attn_implementation='sdpa')
with torch.no_grad():actual=trainer._token_logprobs(batch)[0]
eager_error=float((actual-direct(eager)).abs().max())
sdpa_difference=float((actual-direct(sdpa)).abs().max())
assert trainer.model.base_model.model.config._attn_implementation=='eager'
assert eager_error<1e-5,(eager_error,sdpa_difference)
assert sdpa_difference>1e-4,(eager_error,sdpa_difference)

qtrainer=Trainer(str(test_root/'qwen'),tokenizer_path='/data/fd/zhangrunzhe/models/qwen3-8b-b968826')
qdefault=AutoModelForCausalLM.from_pretrained(test_root/'qwen')
assert qtrainer.model.base_model.model.config._attn_implementation==qdefault.config._attn_implementation
with torch.no_grad():qerror=float((qtrainer._token_logprobs(batch)[0]-direct(qdefault)).abs().max())
assert qerror<1e-5,qerror
report=dict(passed=True,gemma_trainer_backend=trainer.model.base_model.model.config._attn_implementation,
 gemma_eager_logprob_max_abs_error=eager_error,gemma_sdpa_logprob_max_abs_difference=sdpa_difference,
 qwen_default_backend=qdefault.config._attn_implementation,qwen_logprob_max_abs_error=qerror,
 gpu_used=False,tiny_weights_preserved=str(test_root))
(out/'cpu_attention_check.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report))
