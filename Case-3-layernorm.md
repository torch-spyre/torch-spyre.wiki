**Layernorm is under development, so this section is intended as a reference only.**

### 1. Find target op in existing DDLs

LayerNorm is decomposed into [layernormnorm](https://github.ibm.com/ai-chip-toolchain/deeptools/blob/master/ddc/ddl_templates/layernormnorm.ddl), [exx2](https://github.ibm.com/ai-chip-toolchain/deeptools/blob/master/ddc/ddl_templates/summeanmaxexx2.ddl#L53), and [layernorm_scale](https://github.ibm.com/ai-chip-toolchain/deeptools/blob/master/ddc/ddl_templates/unary_parallel.ddl#L21).