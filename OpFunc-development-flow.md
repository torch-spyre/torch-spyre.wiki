This workflow shows the way on how you should write a new opfunc.

Does a DDL exist which is semantically the same as target op? or  
Is the op easy to write a new DDL? or  
Is the op data operation?  
- Yes: Does target op have a default decomposition in pytorch upstream?  
  - Yes ([softplus](https://github.com/torch-spyre/torch-spyre/pull/153), gelu):  
    1. Add custom op (to prevent the default decomposition)
    2. Add lowering

  - No: Does target op have a default lowering in pytorch upstream?
    - Yes ([mean](https://github.com/torch-spyre/torch-spyre/pull/109), add):  
           Register op name in torch-spyre/_inductor/opfuncs.py
    - No (exx2, cat):
        1. Add customize op
        2. Add lowering
- No: Is target op decomposed to sub-ops representing DDLs?
  - Yes: Does target op have a default decomposition in pytorch upstream?
    - Yes (softmax): Nothing to do
    - No (layernorm): 
        1. Decompose the op to sub-ops
        2. Foreach op, go to the top
  - No: Does target op have a default decomposition in pytorch upstream?
    - Yes: Are there some sub-ops that cannot be compiled or fallen back to CPU?
      - Yes: Disable the default decomposition in torch_spyre/_inductor/preload.py
    - Does target op have a default lowering in pytorch upstream? 
      - Yes: Unregister it in torch_spyre/_inductor/lowering.py
    - Define an eager CPU fallback in torch_spyre/fallbacks.py