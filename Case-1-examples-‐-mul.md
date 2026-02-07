1. Find target op in existing DDLs

    * [Mul](https://github.ibm.com/ai-chip-toolchain/deeptools/blob/master/ddc/ddl_templates/broadcast_ops.ddl#L19) is in broadcast_ops.ddl.

2. Check if target op is decomposed into sub ops. 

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

3. Check lowering result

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

4. Define op

Define op as a function in [SpyreOpFuncs](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/spyre_kernel.py#L89) class, since we want to map `ops.mul(load, load_1)` in LoopLevel IR to Spyre kernel spec.

```
    @staticmethod
    def mul(a, b):
        return PointwiseOp("mul", [a, b])
```