You can learn about the case 1 workflow through the examples of gelu, mean, and mul ops.

1. Find target op in existing DDLs
    * For example, you can find DeepTools supports [gelu](https://github.ibm.com/ai-chip-toolchain/deeptools/blob/master/ddc/ddl_templates/unary_parallel.ddl#L17) in unary_parallel.ddl. 
    * Also, [mean](https://github.ibm.com/ai-chip-toolchain/deeptools/blob/master/ddc/ddl_templates/summeanmaxexx2.ddl#L44) is in summeanmaxexx2.ddl.
    * [Mul](https://github.ibm.com/ai-chip-toolchain/deeptools/blob/master/ddc/ddl_templates/broadcast_ops.ddl#L19) is in broadcast_ops.ddl.
2. Check if target op is decomposed into sub ops. 
    * For example, gelu is decomposed and this is not what we want because we want to associate gelu op with gelu in DDL.
    * In contrast, mean is not decomposed. We can skip step 4.
    * Mul is not decomposed anymore. In such a case, we can just go step 3 and done! You don't need any other steps.

**Note that** currently [gelu](https://github.com/torch-spyre/torch-spyre/pull/185), [mean](https://github.com/torch-spyre/torch-spyre/pull/109), and mul are already supported in torch-spyre, so if you want to reproduce the procedures below as your practice, you need to disable them in torch-spyre.

* [Gelu](https://github.com/torch-spyre/torch-spyre/wiki/Case-1-examples-%E2%80%90-gelu)
* [Mean](https://github.com/torch-spyre/torch-spyre/wiki/Case-1-examples-%E2%80%90-mean)
* [Mul](https://github.com/torch-spyre/torch-spyre/wiki/Case-1-examples-%E2%80%90-mul)

To check gelu case, write gelu.py like [this](https://github.com/torch-spyre/torch-spyre/blob/main/examples/gelu.py):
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
You can find a fx_graph_readable.py in generated directory torch_compile_debug, and it shows that gelu is decompsed into mul, erf and add. This is not what we want. We want to have a single gelu op in fx graph so that we can associate it with a gelu in the DDL.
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

3. Register an op

Register [op func](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/spyre_kernel.py#L129-L131) as a function in SpyreOpFuncs class.

```
    @staticmethod
    def gelu(x):
        return PointwiseOp("gelu", [x])
```

4. Define a custom op and decomposition to suppress the default decomposition

Define a custom [gelu op](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/customops.py#L144-L154) in customops.py.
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

Then, define [custom decomposition](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/decompositions.py#L60-L73) in decompositions.py as the monkey patch way to overwrite torch.nn.functional.gelu with torch.ops.spyre.gelu, which is defined as custom op. Defining decomposition decides how fx graph is constructed. Following definition aims to output a spyre.gelu op in fx graph for torch.nn.functional.gelu on spyre.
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

You can confirm gelu is not decomposed to see fx_graph_readable.py. 

Run
```
TORCH_COMPILE_DEBUG=1 python gelu.py
```

Check fx_graph_readable.py in torch_compile_debug directory. You can find a custom op torch.ops.spyre.gelu is used as expected.
```
class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f16[512, 1024]"):
         # File: /home/horie/dt-inductor/torch-spyre/torch_spyre/_inductor/decompositions.py:68 in spyre_gelu, code: return torch.ops.spyre.gelu(input, approximate)
        gelu: "f16[512, 1024]" = torch.ops.spyre.gelu.default(arg0_1);  arg0_1 = None
        return (gelu,)
```

5. Define a lowering

[Lowering](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/lowering.py#L217-L235) describes how to lower each op in fx graph into Inductor IR. Following is an example of lowering for torch.ops.spyre.gelu.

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

You can check the lowering result in ir_pre_fusion.txt in torch_compile_debug directory.

Run
```
TORCH_COMPILE_DEBUG=1 python gelu.py
```

Check ir_pre_fusion.txt.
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

For the lowering of mean, please check [this](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/lowering.py#L201-L214) and try to check the lowering result.