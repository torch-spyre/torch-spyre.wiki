**Layernorm is under development, so this section is intended as a reference only.**

### 1. Find target op in existing DDLs

LayerNorm is decomposed into [layernormnorm](https://github.ibm.com/ai-chip-toolchain/deeptools/blob/master/ddc/ddl_templates/layernormnorm.ddl), [exx2](https://github.ibm.com/ai-chip-toolchain/deeptools/blob/master/ddc/ddl_templates/summeanmaxexx2.ddl#L53), and [layernorm_scale](https://github.ibm.com/ai-chip-toolchain/deeptools/blob/master/ddc/ddl_templates/unary_parallel.ddl#L21) in DeepTools.

We need to decompose LayerNorm into these three sub ops also in torch-spyre.

### 2. Check how target op is decomposed into sub ops by default

Prepare a python script like:
```
import torch

DEVICE = torch.device("spyre")
torch.manual_seed(0xAFFE)

embedding = torch.randn(64, 128, 64)

layer_norm = torch.nn.LayerNorm(embedding_dim)
cpu_result = layer_norm(embedding)

layer_norm_device = layer_norm.to(DEVICE)
embedding_device = embedding.to(DEVICE)

compiled = torch.compile(lambda a: layer_norm_device(a))
compiled_result = compiled(embedding_device).cpu()
     :
```

