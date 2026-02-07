### 1. Find target op in existing DDLs

You can find DeepTools supports [gelu](https://github.ibm.com/ai-chip-toolchain/deeptools/blob/master/ddc/ddl_templates/unary_parallel.ddl#L17) in unary_parallel.ddl. 

### 2. Check if target op is decomposed into sub ops

By default, gelu is decomposed into sub-ops, but this is not what we want. We want to associate the gelu op with the corresponding gelu DDL.

To check decomposition of gelu, write gelu.py like [this](https://github.com/torch-spyre/torch-spyre/blob/main/examples/gelu.py):
```
import torch

import torch.nn.functional as F

DEVICE = torch.device("spyre")
torch.manual_seed(0xAFFE)

x = torch.rand(512, 1024, dtype=torch.float16)
x_device = x.to(DEVICE)
compiled = torch.compile(lambda a: F.gelu(a))
compiled_result = compiled(x_device).cpu()
    :
```

Run gelu.py with TORCH_COMPILE_DEBUG=1 to get a fx graph in log files.
```
TORCH_COMPILE_DEBUG=1 python gelu.py
```
You can find fx_graph_readable.py in the generated torch_compile_debug directory, which shows that gelu is decomposed into mul, erf, and add. This is not the desired behavior. We want gelu to appear as a single op in the FX graph so that it can be directly associated with a gelu op in the DDL.
```
class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f16[512, 1024]"):
         # File: /home/horie/dt-inductor/torch-spyre/examples/gelu.py:31 in <lambda>, code: compiled = torch.compile(lambda a: F.gelu(a))
        mul: "f16[512, 1024]" = torch.ops.aten.mul.Tensor(arg0_1, 0.5)
        mul_1: "f16[512, 1024]" = torch.ops.aten.mul.Tensor(arg0_1, 0.7071067811865476);  arg0_1 = None
        erf: "f16[512, 1024]" = torch.ops.aten.erf.default(mul_1);  mul_1 = None
        add: "f16[512, 1024]" = torch.ops.aten.add.Tensor(erf, 1);  erf = None
        mul_2: "f16[512, 1024]" = torch.ops.aten.mul.Tensor(mul, add);  mul = add = None
        return (mul_2,)
```

### 3. Define op

Define op as a function in [SpyreOpFuncs](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/spyre_kernel.py#L89) class.

```
    @staticmethod
    def gelu(x):
        return PointwiseOp("gelu", [x])
```

### 4. Define a custom op and decomposition to suppress the default decomposition

Define a custom gelu op in [customops.py](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/customops.py).
```
@torch.library.custom_op("spyre::gelu", mutates_args=(), device_types="spyre")
def gelu(
    input: torch.Tensor,
    approximate: str = "none",
) -> torch.Tensor:
    pass


@gelu.register_fake
def _(input: torch.Tensor, approximate: str = "none"):
    return input.new_empty(input.size())
```

Next, define a custom decomposition in [decompositions.py](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/decompositions.py). There are two approaches to controlling how the FX graph is constructed:

- Use @register_decomposition when a torch op should be decomposed into multiple ATen ops (see [gt_decomp](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/decompositions.py#L139)).
- Replace a torch op with a custom op when the torch op should be substituted with a custom op via monkey patching.

In the case of gelu, we use the monkey patch approach to replace torch.nn.functional.gelu with torch.ops.spyre.gelu, which is defined as a custom op.

```
orig_gelu = torch.nn.functional.gelu

def spyre_gelu(
    input: torch.Tensor,
    approximate: str = "none",
) -> torch.Tensor:
    if input.device.type == "spyre":
        return torch.ops.spyre.gelu(input, approximate)
    else:
        return orig_gelu(input, approximate=approximate)


torch.nn.functional.gelu = spyre_gelu
```

You can confirm gelu is not decomposed in fx_graph_readable.py. 

Run
```
TORCH_COMPILE_DEBUG=1 python gelu.py
```

You can confirm from fx_graph_readable.py that gelu remains as a single op in the FX graph and is replaced with a custom op.
```
class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f16[512, 1024]"):
         # File: /home/horie/dt-inductor/torch-spyre/torch_spyre/_inductor/decompositions.py:68 in spyre_gelu, code: return torch.ops.spyre.gelu(input, approximate)
        gelu: "f16[512, 1024]" = torch.ops.spyre.gelu.default(arg0_1);  arg0_1 = None
        return (gelu,)
```

### 5. Define a lowering

[Lowering](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/lowering.py#L217-L235) describes how each op is lowered into Inductor IR (LoopLevel IR). The following shows the lowering definition for torch.ops.spyre.gelu.

```
lowering.register_op_dtype_propagation_rules(
    "gelu", lowering.ELEMENTWISE_TYPE_PROMOTION_KIND.DEFAULT, None
)

@lowering.register_lowering(torch.ops.spyre.gelu)
def lower_gelu(x, approximate="none"):
    pw = Pointwise.create(
        device=x.get_device(),
        dtype=x.get_dtype(),
        inner_fn=lambda index: lowering.ops_wrapper(torch.ops.spyre.gelu.__name__)(
            x.make_loader()(index)
        ),
        ranges=x.get_size(),
        origin_node=x.get_origin_node(),
        traceback=x.get_traceback(),
    )
    pw.realize()
    return pw
```

This builds a pointwise kernel that evaluates gelu element‑wise over the input tensor.

- ranges=x.get_size() defines the iteration domain
- Index in inner_fn is the multi‑dimensional coordinate within the iteration domain defined by the "ranges". Ranges specifies the shape of the pointwise computation, while index represents the current position inside that shape. For example, range and index represent a nested loop like:

```
for i0 in range(d0):
    for i1 in range(d1):
        ...
            for in in range(dn):
                value = inner_fn((i0, i1, ..., in))

```
- x.make_loader() returns a callable that loads a single element of x. 
- lowering.ops_wrapper(torch.ops.spyre.gelu.__name__) retrieves the op name and wraps it into the callable that implements the gelu.

You can check the lowering result in ir_pre_fusion.txt in the torch_compile_debug directory.

Run
```
TORCH_COMPILE_DEBUG=1 python gelu.py
```

Check LoopLevel IR generated in ir_pre_fusion.txt.
```
op0: SchedulerNode(ComputedBuffer)
op0.writes = [MemoryDep('buf0', 1024*c0 + c1, {c0: 512, c1: 1024})]
op0.unmet_dependencies = []
op0.met_dependencies = [MemoryDep('arg0_1', 1024*c0 + c1, {c0: 512, c1: 1024})]
op0.outputs = [
    buf0: ComputedBuffer
    buf0.layout = FixedLayout('spyre:0', torch.float16, size=[512, 1024], stride=[1024, 1])
    buf0.users = [NodeUser(node=OUTPUT, can_inplace=False, is_weak=False)]
]
op0.group.device = spyre:0
op0.group.iteration = (524288, 1)
op0.sizes = ([512, 1024], [])
arg0_1_layout = FixedLayout('spyre:0', torch.float16, size=[512, 1024], stride=[1024, 1])
buf0_layout = FixedLayout('spyre:0', torch.float16, size=[512, 1024], stride=[1024, 1])
class op0_loop_body:
    var_ranges = {p0: 512, p1: 1024}
    index0 = 1024*p0 + p1
    def body(self, ops):
        get_index = self.get_index('index0')
        load = ops.load('arg0_1', get_index)
        gelu = ops.gelu(load)
        get_index_1 = self.get_index('index0')
        store = ops.store('buf0', get_index_1, gelu, None)
        return store
```

It is something like:
```
for p0 in range(512):
    for p1 in range(1024):
        index = 1024 * p0 + p1
        val = load(x, index)           # load an element from x with index 
        out = gelu(val)                # calc gelu
        store(out_buf, index, out)     # store result to out_buf with index
```

`ops.gelu(load)` in LoopLevel IR is the invocation of the function defined in step 3:

```
    @staticmethod
    def gelu(x):
        return PointwiseOp("gelu", [x])
```

The string "gelu" in PointwiseOp("gelu", [x]) is used in the subsequent lowering step toward the kernel spec.

With the steps described so far, gelu works successfully and the results are shown:
```
CPU result
tensor([[0.0451, 0.6396, 0.6504,  ..., 0.3240, 0.0468, 0.7671],
        [0.2732, 0.6470, 0.1300,  ..., 0.0687, 0.0147, 0.2903],
        [0.2294, 0.2271, 0.7676,  ..., 0.3748, 0.3152, 0.1531],
        ...,
        [0.8154, 0.5420, 0.0903,  ..., 0.2981, 0.4785, 0.0222],
        [0.6465, 0.3945, 0.0869,  ..., 0.0815, 0.5938, 0.5562],
        [0.1112, 0.5078, 0.4565,  ..., 0.0396, 0.6284, 0.2045]],
       dtype=torch.float16)
Spyre Compiled result
tensor([[0.0451, 0.6387, 0.6494,  ..., 0.3242, 0.0468, 0.7666],
        [0.2729, 0.6455, 0.1299,  ..., 0.0687, 0.0147, 0.2900],
        [0.2292, 0.2271, 0.7666,  ..., 0.3745, 0.3154, 0.1531],
        ...,
        [0.8145, 0.5410, 0.0903,  ..., 0.2979, 0.4780, 0.0222],
        [0.6455, 0.3936, 0.0869,  ..., 0.0814, 0.5938, 0.5557],
        [0.1112, 0.5068, 0.4561,  ..., 0.0396, 0.6279, 0.2043]],
       dtype=torch.float16)
Max delta Compiled Spyre vs. CPU: 0.00146484375
```

Let's walk through the subsequent stages of the LoopLevel IR.

### 6. Check Spyre kernel spec


Find output_code.py in the torch_compile_debug directory. KernelSpec is the result of lowering from LoopLevel IR, performed by [spyre_kernel.py](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/spyre_kernel.py). In this file, you can see the op specified as `gelu`, along with its dimensions, arguments, and other details. The SDSC is given as `sdsc_fused_gelu_0`.

```
sdsc_fused_gelu_0 = async_compile.sdsc('sdsc_fused_gelu_0',
    KernelSpec(
        op='gelu',
        is_reduction=False,
        dimensions=[512, 1024],
        scales=[[1, 1], [1, 1]],
        op_info={'core_division': [[1, 1, 1], [1, 1, 1]]},
        args=[
            TensorArg(is_input=True, arg_index=0, dtype=torch.float16, host_size=[512, 1024], allocation={}, device_layout=SpyreTensorLayout(device_size=[16, 512, 64], dim_map =[1, 0, 1], format=StickFormat.Dense, device_dtype=DataFormats.SEN169_FP16)),
            TensorArg(is_input=False, arg_index=1, dtype=torch.float16, host_size=[512, 1024], allocation={}, device_layout=SpyreTensorLayout(device_size=[16, 512, 64], dim_map =[1, 0, 1], format=StickFormat.Dense, device_dtype=DataFormats.SEN169_FP16)),
        ]
    )
)
```


Additionally, output_code.py includes the runner code, which contains a call to `sdsc_fused_gelu_0.run(arg0_1, buf0)`. The `run` function is defined in the [runtime component](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/runtime/kernel_runner.py#L36).

```
class Runner:
    def __init__(self, partitions):
        self.partitions = partitions

    def recursively_apply_fns(self, fns):
        new_callables = []
        for fn, c in zip(fns, self.partitions):
            new_callables.append(fn(c))
        self.partitions = new_callables

    def call(self, args):
        arg0_1, = args
        args.clear()
        assert_size_stride(arg0_1, (512, 1024), (1024, 1))
        buf0 = spyre_empty_with_layout((512, 1024), (1024, 1), torch.float16, SpyreTensorLayout(device_size=[16, 512, 64], dim_map =[1, 0, 1], format=StickFormat.Dense, device_dtype=DataFormats.SEN169_FP16))
        # [Provenance debug handles] sdsc_fused_gelu_0:1
        sdsc_fused_gelu_0.run(arg0_1, buf0)
        del arg0_1
        return (buf0, )
```

### 7. Check SDSC (sdsc.json)

Find the `sdsc_fused_gelu_0` directory under /tmp/torchinductor_*/, where sdsc.json is generated. This serves as the connection point to the DeepTools DDL via the name `gelu`.

SDSC construction is handled by the [codegen component](https://github.com/torch-spyre/torch-spyre/tree/main/torch_spyre/_inductor/codegen).


```
{
  "gelu": {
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
    src="https://github.com/user-attachments/assets/41e50a4a-898a-44a9-b533-300965b36add"
  />
</p>


