## Case 1: Target op matches an existing DDL
* You can just use the DDL in torch-spyre
    * Register the target op in torch-spyre
        * Disable the upstream decomposition (with monkey patch) if the op is decomposed into multiple ops in the generated fx graph
    * [Examples - gelu, mean, mul](https://github.com/torch-spyre/torch-spyre/wiki/Case-1-examples)

## Case 2: Target op does not match an existing DDL, but it is easy to define a new DDL
* You can first try to define a new DDL in DeepTools
    * Define a DDL in DeepTools, then try Case 1.
    * [Examples - equal, notequal](https://github.com/torch-spyre/torch-spyre/wiki/Case-2-examples)

## Case 3: Target op can be implemented using multiple DDLs
* Goal is to maximize the reuse of existing DDLs. So, check if sub-ops in the FX graph match any DDL. 
    * A. If upstream decomposition works, use it and try Case 1. 
        * [Example - softmax](https://github.com/torch-spyre/torch-spyre/wiki/Case-3-softmax)
    *  B. If no suitable decomposition exists or it does not fit DDLs
        * Try to define a custom decomposition to align custom sub-op decomposition with DDL
            * [Example - layernorm](https://github.com/torch-spyre/torch-spyre/wiki/Case-3-layernorm)
        * If it is still too difficult, try Case 5.

## Case 4: Target op handles data operation
* DeepTools does not have a DDL for data operation but it still generates SDSC via dcg
* First try to run DeepTools and find the generated SDSCs
* Next step is to try to …


## Case 5: CPU fallback
* If it turned out compiling the target op is difficult, you can define CPU fallback (1. sin, cos, arange, new_ones,  2. full->fill->cpu fallback)
    * Define an eager CPU fallback in torch_spyre/fallbacks.py

## Case 5: CPU fallback
If compiling the target operation is too complex or not feasible, you can implement a CPU fallback. This ensures the operation runs correctly by falling back to CPU execution when necessary.

Torch Inductor provides an implicit fallback mechanism to eager operations. If we define eager ops that run on CPU instead of Spyre, the compiled target ops will automatically fall back to CPU via this mechanism.

  * [Examples - sin, cos, arange, etc](https://github.com/torch-spyre/torch-spyre/blob/a37449886c2afb2e4ad4dd406284480b65e60927/torch_spyre/fallbacks.py#L202-L220)
  * Refer to the comments in [torch_spyre/fallbacks.py](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/fallbacks.py) for detailed guidance.
