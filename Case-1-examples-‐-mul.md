### 1. Find target op in existing DDLs

    * [Mul](https://github.ibm.com/ai-chip-toolchain/deeptools/blob/master/ddc/ddl_templates/broadcast_ops.ddl#L19) is in broadcast_ops.ddl.

### 2. Check if target op is decomposed into sub ops. 

    * Mul is not decomposed.　Let's check it using mul.py:
```
import torch

DEVICE = torch.device("spyre")
torch.manual_seed(0xAFFE)

x = torch.rand(128, 64, dtype=torch.float16)
y = torch.rand(128, 64, dtype=torch.float16)

cpu_result = torch.mul(x, y)

x_device = x.to(DEVICE)
y_device = y.to(DEVICE)

compiled = torch.compile(lambda a, b: torch.mul(a, b))
compiled_result = compiled(x_device, y_device).cpu()

print(f"CPU result\n{cpu_result}")
print(f"Spyre Compiled result\n{compiled_result}")
cpu_delta = torch.abs(compiled_result - cpu_result).max()

print(f"Max delta Compiled Spyre vs. CPU: {cpu_delta}")

```

Run mul.py with TORCH_COMPILE_DEBUG=1 to get a fx graph in log files.
```
TORCH_COMPILE_DEBUG=1 python mul.py
```

```
    def forward(self, arg0_1: "f16[128, 64]", arg1_1: "f16[128, 64]"):
         # File: /home/horie/dt-inductor/torch-spyre/examples/mul.py:15 in <lambda>, code: compiled = torch.compile(lambda a, b: torch.mul(a, b))
        mul: "f16[128, 64]" = torch.ops.aten.mul.Tensor(arg0_1, arg1_1);  arg0_1 = arg1_1 = None
        return (mul,)
```

### 3. Check lowering result

Even without your lowering definition, you can find ir_pre_fusion.py in the generated torch_compile_debug directory. 

```
class op0_loop_body:
    var_ranges = {p0: 128, p1: 64}
    index0 = 64*p0 + p1
    def body(self, ops):
        get_index = self.get_index('index0')
        load = ops.load('arg0_1', get_index)
        get_index_1 = self.get_index('index0')
        load_1 = ops.load('arg1_1', get_index_1)
        mul = ops.mul(load, load_1)
        get_index_2 = self.get_index('index0')
        store = ops.store('buf0', get_index_2, mul, None)
        return store
```

This is because [upstream lowering definition](https://github.com/pytorch/pytorch/blob/main/torch/_inductor/lowering.py#L6609) handles it.

```
@register_lowering([aten.mul], broadcast=True)
def mul(a, b):
    both_bool = is_boolean_type(a) and is_boolean_type(b)
    if both_bool:
        return logical_and(a, b)
    else:
        fn = ops_wrapper(aten.mul.__name__)
        return make_pointwise(fn)(a, b)
```

### 4. Define op

Define op as a function in [SpyreOpFuncs](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/spyre_kernel.py#L89) class, since we want to map `ops.mul(load, load_1)` in LoopLevel IR to Spyre kernel spec.

```
    @staticmethod
    def mul(a, b):
        return PointwiseOp("mul", [a, b])
```

With the steps described so far, mul works successfully and the results are shown:
```
CPU result
tensor([[0.0592, 0.1818, 0.6382,  ..., 0.3274, 0.3213, 0.0886],
        [0.3267, 0.0446, 0.0331,  ..., 0.1726, 0.5864, 0.3555],
        [0.3965, 0.2805, 0.0655,  ..., 0.4441, 0.5776, 0.0745],
        ...,
        [0.1346, 0.2556, 0.2764,  ..., 0.0232, 0.0823, 0.0013],
        [0.2429, 0.4666, 0.5757,  ..., 0.7788, 0.2001, 0.2698],
        [0.5347, 0.0368, 0.4504,  ..., 0.2551, 0.0893, 0.2246]],
       dtype=torch.float16)
Spyre Compiled result
tensor([[0.0591, 0.1816, 0.6377,  ..., 0.3267, 0.3208, 0.0886],
        [0.3262, 0.0446, 0.0331,  ..., 0.1726, 0.5859, 0.3555],
        [0.3960, 0.2803, 0.0654,  ..., 0.4443, 0.5771, 0.0746],
        ...,
        [0.1345, 0.2554, 0.2764,  ..., 0.0232, 0.0824, 0.0013],
        [0.2429, 0.4668, 0.5752,  ..., 0.7783, 0.2000, 0.2695],
        [0.5342, 0.0369, 0.4497,  ..., 0.2554, 0.0892, 0.2246]],
       dtype=torch.float16)
Max delta Compiled Spyre vs. CPU: 0.00146484375
```

### 5. Check Spyre kernel spec

Find output_code.py in the torch_compile_debug directory.
```
sdsc_fused_mul_0 = async_compile.sdsc('sdsc_fused_mul_0',
    KernelSpec(
        op='mul',
        is_reduction=False,
        dimensions=[128, 64],
        scales=[[1, 1], [1, 1], [1, 1]],
        op_info={'core_division': [[1, 1, 1], [1, 1, 1], [1, 1, 1]]},
        args=[
            TensorArg(is_input=True, arg_index=0, dtype=torch.float16, host_size=[128, 64], allocation={}, device_layout=SpyreTensorLayout(device_size=[1, 128, 64], dim_map =[1, 0, 1], format=StickFormat.Dense, device_dtype=DataFormats.SEN169_FP16)),
            TensorArg(is_input=True, arg_index=1, dtype=torch.float16, host_size=[128, 64], allocation={}, device_layout=SpyreTensorLayout(device_size=[1, 128, 64], dim_map =[1, 0, 1], format=StickFormat.Dense, device_dtype=DataFormats.SEN169_FP16)),
            TensorArg(is_input=False, arg_index=2, dtype=torch.float16, host_size=[128, 64], allocation={'lx': 0}, device_layout=SpyreTensorLayout(device_size=[1, 128, 64], dim_map =[1, 0, 1], format=StickFormat.Dense, device_dtype=DataFormats.SEN169_FP16)),
        ]
    )
)
```

### 6. Check SDSC

Find the `sdsc_fused_mul_0` directory under /tmp/torchinductor_*/.

```
{
  "mul": {
    "sdscFoldProps_": [
      {
        "factor_": 1,
        "label_": "time"
      }
    ],

```


### Overall compilation flow

<p align="center">
  <img
    width="180"
    alt="Overall Flow of SDSC Generation"
    src="https://github.com/user-attachments/assets/1bae2b1d-1db2-48b7-95cf-76b89513cf2b"
  />
</p>

