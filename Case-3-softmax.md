First of all, DeepTools does not have a softmax DDL. Also, it is not so easy to implement a new DDL unlike [equal](https://github.com/michihirohorie/torch-spyre/wiki/Case-2-examples).
However, softmax is decomposed to sub ops by the upstream decomposition and all of them are already supported in DeepTools. 
You don't need any more action for softmax, which is already supported.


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


### Overall compilation flow

<p align="center">
  <img
    width="180"
    alt="Overall Flow of SDSC Generation"
    src="https://github.com/user-attachments/assets/9ed698fe-2ef0-4cfb-8dff-b13943cfc0bf"
  />
</p>
