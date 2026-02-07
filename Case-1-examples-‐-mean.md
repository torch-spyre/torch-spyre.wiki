1. Find target op in existing DDLs

[Mean](https://github.ibm.com/ai-chip-toolchain/deeptools/blob/master/ddc/ddl_templates/summeanmaxexx2.ddl#L44) is in summeanmaxexx2.ddl.

2. Check if target op is decomposed into sub ops. 
    
Mean is not decomposed. Write mean.py to check it:

```
import torch


DEVICE = torch.device("spyre")
torch.manual_seed(0xAFFE)

x = torch.rand(128, 64, dtype=torch.float16)

cpu_result = torch.mean(x, dim=0)

x_device = x.to(DEVICE)

compiled = torch.compile(lambda a: torch.mean(a, dim=0))
compiled_result = compiled(x_device).cpu()

print(f"CPU result\n{cpu_result}")
print(f"Spyre Compiled result\n{compiled_result}")
cpu_delta = torch.abs(compiled_result - cpu_result).max()

print(f"Max delta Compiled Spyre vs. CPU: {cpu_delta}")
```

Run mean.py with TORCH_COMPILE_DEBUG=1 to get a fx graph in log files.
```
TORCH_COMPILE_DEBUG=1 python mean.py
```
You can find fx_graph_readable.py in the generated torch_compile_debug directory, which shows that torch.mean is translated to torch.ops.aten.mean.dim.

```
class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f16[128, 64]"):
         # File: /home/horie/dt-inductor/torch-spyre/examples/mean.py:13 in <lambda>, code: compiled = torch.compile(lambda a: torch.mean(a, dim=0))
        mean: "f16[64]" = torch.ops.aten.mean.dim(arg0_1, [0]);  arg0_1 = None
        return (mean,)
```


3. Define a lowering

```
@register_spyre_lowering(torch.ops.aten.mean.dim)
def lower_mean(x, axis=None, keepdim=False, *, dtype=None):
    kwargs = lowering._make_reduction_inner(
        x, axis=axis, keepdims=keepdim, dtype=x.dtype, override_return_dtype=None
    )
    size = x.get_size()
    denom = torch._inductor.utils.sympy_product(size[i] for i in axis)
    scaling_factor = 1.0 / denom
    op_info = {"constants": {"scaling_factor": scaling_factor}}
    result = SpyreReduction.create(
        reduction_type="mean", input_node=x, op_info=op_info, **kwargs
    )
    result.realize()
    return result
```