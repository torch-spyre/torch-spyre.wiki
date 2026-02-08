DeepTools does not have softmax DDL. Also, it is not so easy to implement a new DDL unlike [equal](https://github.com/michihirohorie/torch-spyre/wiki/Case-2-examples).
However, you don't need any more action for softmax. It is decomposed to sub ops by the upstream decomposition and all of them are already supported in DeepTools. 



### 1. Check if target op is decomposed into sub ops

You can run [softmax.py](https://github.com/torch-spyre/torch-spyre/blob/main/examples/softmax.py) with

```
TORCH_COMPILE_DEBUG=1 python softmax.py
```

Check fx_graph_readable.py

```
class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f16[512, 1024]"):
         # File: /home/horie/dt-inductor/torch-spyre/examples/softmax.py:33 in <lambda>, code: compiled_sm = torch.compile(lambda a: torch.softmax(a, dim=0))
        amax: "f16[1, 1024]" = torch.ops.aten.amax.default(arg0_1, [0], True)
        sub: "f16[512, 1024]" = torch.ops.aten.sub.Tensor(arg0_1, amax);  arg0_1 = amax = None
        exp: "f16[512, 1024]" = torch.ops.aten.exp.default(sub);  sub = None
        sum_1: "f16[1, 1024]" = torch.ops.aten.sum.dim_IntList(exp, [0], True)
        div: "f16[512, 1024]" = torch.ops.aten.div.Tensor(exp, sum_1);  exp = sum_1 = None
        return (div,)
```

You'll get results.
```
       :
Spyre Compiled result
tensor([[0.0012, 0.0025, 0.0026,  ..., 0.0019, 0.0012, 0.0028],
        [0.0017, 0.0025, 0.0014,  ..., 0.0013, 0.0011, 0.0017],
        [0.0016, 0.0016, 0.0029,  ..., 0.0020, 0.0017, 0.0014],
        ...,
        [0.0030, 0.0023, 0.0013,  ..., 0.0018, 0.0021, 0.0012],
        [0.0026, 0.0020, 0.0013,  ..., 0.0013, 0.0024, 0.0023],
        [0.0014, 0.0022, 0.0021,  ..., 0.0012, 0.0024, 0.0015]],
       dtype=torch.float16)
Max delta Compiled Spyre vs. CPU: 2.47955322265625e-05
```

Please check LoopLevel IR, Spyre kernel spec, and SDSC by yourself.

### Overall compilation flow

<p align="center">
  <img
    width="180"
    alt="Overall Flow of SDSC Generation"
    src="https://github.com/user-attachments/assets/9ed698fe-2ef0-4cfb-8dff-b13943cfc0bf"
  />
</p>
