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

You can check the lowering result in ir_pre_fusion.txt in the torch_compile_debug directory.

Run
```
TORCH_COMPILE_DEBUG=1 python gelu.py
```

Check ir_pre_fusion.txt.
```
class op0_loop_body:
    var_ranges = {p0: 64, p1: 32}
    index0 = p0 + 64*p1
    index1 = p0
    def body(self, ops):
        get_index = self.get_index('index0')
        load = ops.load('arg0_1', get_index)
        reduction = ops.reduction(torch.float16, torch.float16, 'mean', load)
        get_index_1 = self.get_index('index1')
        store_reduction = ops.store_reduction('buf0', get_index_1, reduction)
        return None
```


By defining the lowering, mean works successfully and the results are shown:
```
CPU result
tensor([0.5801, 0.4758, 0.5005, 0.4194, 0.5493, 0.4727, 0.4934, 0.5024, 0.5801,
        0.5410, 0.4434, 0.5146, 0.4082, 0.5176, 0.5508, 0.4519, 0.4158, 0.4614,
        0.5049, 0.4592, 0.5811, 0.5322, 0.4814, 0.4805, 0.4724, 0.5273, 0.5024,
        0.4580, 0.5938, 0.4553, 0.5767, 0.4746, 0.5283, 0.4373, 0.4985, 0.3894,
        0.5654, 0.5254, 0.4797, 0.4861, 0.5117, 0.4512, 0.4463, 0.4983, 0.5298,
        0.5381, 0.4077, 0.6309, 0.5107, 0.5312, 0.4678, 0.4573, 0.4736, 0.5288,
        0.5176, 0.4622, 0.5444, 0.5430, 0.4722, 0.3987, 0.5156, 0.4866, 0.5059,
        0.5112], dtype=torch.float16)
Spyre Compiled result
tensor([0.5781, 0.4756, 0.5000, 0.4199, 0.5488, 0.4731, 0.4941, 0.5039, 0.5811,
        0.5400, 0.4434, 0.5146, 0.4077, 0.5176, 0.5518, 0.4517, 0.4165, 0.4609,
        0.5049, 0.4595, 0.5820, 0.5332, 0.4814, 0.4795, 0.4727, 0.5273, 0.5029,
        0.4575, 0.5938, 0.4561, 0.5771, 0.4741, 0.5283, 0.4370, 0.4985, 0.3906,
        0.5664, 0.5244, 0.4800, 0.4858, 0.5117, 0.4502, 0.4463, 0.4985, 0.5303,
        0.5371, 0.4077, 0.6309, 0.5107, 0.5322, 0.4683, 0.4575, 0.4731, 0.5293,
        0.5176, 0.4629, 0.5439, 0.5430, 0.4722, 0.3994, 0.5166, 0.4873, 0.5059,
        0.5117], dtype=torch.float16)
Max delta Compiled Spyre vs. CPU: 0.001953125

```

Let's walk through the subsequent stages of the LoopLevel IR.

4. 

