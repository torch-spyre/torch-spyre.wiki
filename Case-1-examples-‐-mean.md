### 1. Find target op in existing DDLs

[Mean](https://github.ibm.com/ai-chip-toolchain/deeptools/blob/master/ddc/ddl_templates/summeanmaxexx2.ddl#L44) is in summeanmaxexx2.ddl.

### 2. Check if target op is decomposed into sub ops. 
    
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


### 3. Define a lowering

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
TORCH_COMPILE_DEBUG=1 python mean.py
```

Check ir_pre_fusion.txt.
```
class op0_loop_body:
    var_ranges = {p0: 64, p1: 128}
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
tensor([0.5254, 0.5327, 0.4910, 0.4519, 0.5044, 0.5234, 0.5010, 0.4854, 0.5269,
        0.5278, 0.4980, 0.5371, 0.4707, 0.5332, 0.4905, 0.5146, 0.4971, 0.5063,
        0.5195, 0.4529, 0.5171, 0.4988, 0.5225, 0.4963, 0.4702, 0.4668, 0.4937,
        0.4612, 0.5220, 0.4871, 0.5376, 0.5298, 0.5078, 0.4509, 0.4939, 0.4666,
        0.4832, 0.4707, 0.4783, 0.4905, 0.4846, 0.4875, 0.4836, 0.4910, 0.5322,
        0.5034, 0.4973, 0.5361, 0.5059, 0.5239, 0.5098, 0.4641, 0.5098, 0.5356,
        0.4556, 0.4614, 0.4763, 0.5156, 0.4983, 0.4778, 0.4873, 0.4802, 0.4817,
        0.5151], dtype=torch.float16)
Spyre Compiled result
tensor([0.5254, 0.5332, 0.4917, 0.4521, 0.5039, 0.5244, 0.5020, 0.4858, 0.5273,
        0.5283, 0.4985, 0.5371, 0.4712, 0.5332, 0.4917, 0.5146, 0.4976, 0.5068,
        0.5205, 0.4541, 0.5186, 0.4990, 0.5234, 0.4971, 0.4702, 0.4673, 0.4946,
        0.4614, 0.5215, 0.4873, 0.5381, 0.5303, 0.5078, 0.4512, 0.4941, 0.4673,
        0.4844, 0.4707, 0.4785, 0.4912, 0.4844, 0.4878, 0.4834, 0.4917, 0.5332,
        0.5039, 0.4980, 0.5361, 0.5059, 0.5244, 0.5107, 0.4648, 0.5107, 0.5361,
        0.4561, 0.4624, 0.4766, 0.5156, 0.4980, 0.4790, 0.4883, 0.4810, 0.4819,
        0.5156], dtype=torch.float16)
Max delta Compiled Spyre vs. CPU: 0.00146484375

```

Let's walk through the subsequent stages of the LoopLevel IR.

### 4. Check Spyre kernel spec

```
sdsc_fused_mean_0 = async_compile.sdsc('sdsc_fused_mean_0',
    KernelSpec(
        op='mean',
        is_reduction=True,
        dimensions=[128, 64],
        scales=[[1, 1], [-1, 1]],
        op_info={'constants': {'scaling_factor': 0.00781250000000000}, 'core_division': [[1, 1, 1], [1, 1]]},
        args=[
            TensorArg(is_input=True, arg_index=0, dtype=torch.float16, host_size=[128, 64], allocation={}, device_layout=SpyreTensorLayout(device_size=[1, 128, 64], dim_map =[1, 0, 1], format=StickFormat.Dense, device_dtype=DataFormats.SEN169_FP16)),
            TensorArg(is_input=False, arg_index=1, dtype=torch.float16, host_size=[64], allocation={'lx': 0}, device_layout=SpyreTensorLayout(device_size=[1, 64], dim_map =[0, 0], format=StickFormat.Dense, device_dtype=DataFormats.SEN169_FP16)),
        ]
    )
)
```

### 5. Check SDSC

```
{
  "meannonstick": {
    "sdscFoldProps_": [
      {
        "factor_": 1,
        "label_": "time"
      }
    ],
      :
```

### Overall compilation flow

<p align="center">
  <img
    width="180"
    alt="Overall Flow of SDSC Generation"
    src="https://github.com/user-attachments/assets/c3655a18-3600-4449-a364-2b354c7a2506"
  />
</p>
