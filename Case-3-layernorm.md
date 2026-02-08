**Layernorm is under development, so this section is intended as a reference only.**

### 1. Find target op in existing DDLs

LayerNorm is decomposed into [layernormnorm](https://github.ibm.com/ai-chip-toolchain/deeptools/blob/master/ddc/ddl_templates/layernormnorm.ddl), [exx2](https://github.ibm.com/ai-chip-toolchain/deeptools/blob/master/ddc/ddl_templates/summeanmaxexx2.ddl#L53), and [layernorm_scale](https://github.ibm.com/ai-chip-toolchain/deeptools/blob/master/ddc/ddl_templates/unary_parallel.ddl#L21) in DeepTools.

We need to decompose LayerNorm into these three sub ops also in torch-spyre.

### 2. Check how target op is decomposed into sub ops by default

Prepare a python script like:
```
import torch

DEVICE = torch.device("spyre")
torch.manual_seed(0xAFFE)

embedding = torch.randn(64, 128, 64)

layer_norm = torch.nn.LayerNorm(embedding_dim)
cpu_result = layer_norm(embedding)

layer_norm_device = layer_norm.to(DEVICE)
embedding_device = embedding.to(DEVICE)

compiled = torch.compile(lambda a: layer_norm_device(a))
compiled_result = compiled(embedding_device).cpu()
     :
```


Run layernorm.py with TORCH_COMPILE_DEBUG=1 to get a fx graph in log files.
```
TORCH_COMPILE_DEBUG=1 python layernorm.py
```

You can find `fx_graph_readable.py` in the generated `torch_compile_debug` directory, which shows that LayerNorm is decomposed into multiple sub-ops, but not in the expected way. Instead, we want LayerNorm to be decomposed into `layernormnorm`, `exx2`, and `layernorm_scale` ops in the FX graph so that they can be directly associated with the corresponding ops defined in the DDL.

```
    def forward(self, primals_1: "f32[64]", primals_2: "f32[64]", primals_3: "f32[64, 128, 64]"):
         # File: /home/horie/dt-inductor/torch-spyre/examples/layernorm.py:31 in <lambda>, code: compiled = torch.compile(lambda a: layer_norm_device(a))
        var_mean = torch.ops.aten.var_mean.correction(primals_3, [2], correction = 0, keepdim = True)
        getitem: "f32[64, 128, 1]" = var_mean[0]
        getitem_1: "f32[64, 128, 1]" = var_mean[1];  var_mean = None
        add: "f32[64, 128, 1]" = torch.ops.aten.add.Tensor(getitem, 1e-05);  getitem = None
        rsqrt: "f32[64, 128, 1]" = torch.ops.aten.rsqrt.default(add);  add = None
        sub: "f32[64, 128, 64]" = torch.ops.aten.sub.Tensor(primals_3, getitem_1)
        mul: "f32[64, 128, 64]" = torch.ops.aten.mul.Tensor(sub, rsqrt);  sub = None
        mul_1: "f32[64, 128, 64]" = torch.ops.aten.mul.Tensor(mul, primals_1);  mul = primals_1 = None
        add_1: "f32[64, 128, 64]" = torch.ops.aten.add.Tensor(mul_1, primals_2);  mul_1 = primals_2 = None
        return (add_1, primals_3, getitem_1, rsqrt)
```

### 3. Define a custom op and decomposition to suppress the default decomposition

First define layer_norm custom op:
```
@torch.library.custom_op("spyre::layer_norm", mutates_args=())
def layer_norm(
    x: torch.Tensor,
    normalized_shape: list[int],
    weight: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
    eps: float = 1e-5,
) -> torch.Tensor:
    if len(normalized_shape) != 1:
        raise Unsupported(
            f"spyre.layernorm: unsupported reduction shape {normalized_shape}"
        )
    return torch.native_layer_norm(x, normalized_shape, weight, bias, eps)[0].clone()


@layer_norm.register_fake
def _(
    x: torch.Tensor,
    normalized_shape: list[int],
    weight: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
    eps: float = 1e-5,
):
    return x.new_empty(x.size())
```

For layernormnorm
```
@torch.library.custom_op("spyre::layernormnorm", mutates_args=(), device_types="spyre")
def layernormnorm(  # type: ignore[empty-body]
    x: torch.Tensor,
    mean: torch.Tensor,
    norm_mean: torch.Tensor,
    weight: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
) -> torch.Tensor:
    pass


@layernormnorm.register_fake
def _(
    x: torch.Tensor,
    mean: torch.Tensor,
    norm_mean: torch.Tensor,
    weight: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
) -> torch.Tensor:
    return x.new_empty(x.size())
```

For exx2:
```
@torch.library.custom_op("spyre::exx2", mutates_args=(), device_types="spyre")
def exx2(x: torch.Tensor, exx2Scale: float, useZeroMean: bool) -> torch.Tensor:  # type: ignore[empty-body]
    pass


@exx2.register_fake
def _(x: torch.Tensor, exx2Scale: float, useZeroMean: bool):
    return x.new_empty(x.size()[:-1])
```

For layernormscale:
```
@torch.library.custom_op("spyre::layernormscale", mutates_args=(), device_types="spyre")
def layernormscale(x: torch.Tensor, eps: float) -> torch.Tensor:  # type: ignore[empty-body]
    pass


@layernormscale.register_fake
def _(x: torch.Tensor, eps: float) -> torch.Tensor:
    return x.new_empty(x.size())
```

Definition of decomposition is as follows, describing how the custom op `layer_norm` is decomposed.
```
@register_decomposition([torch.ops.spyre.layer_norm])
def layernorm_decomp(
    input: torch.Tensor,
    normalized_shape: list[int],
    weight: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
    eps: float = 1e-5,
) -> torch.Tensor:
    mean = torch.ops.spyre.exx2(input, 1.0 / normalized_shape[0], False)
    norm_mean = torch.ops.spyre.layernormscale(mean, eps)
    return torch.ops.spyre.layernormnorm(input, mean, norm_mean, weight, bias)

```

### 4. Define a lowering

For layernormnorm:
```
@register_spyre_lowering(torch.ops.spyre.layernormnorm)
def lower_layernormnorm(x, mean, norm_mean, weight, bias):
    fn = lowering.ops_wrapper(torch.ops.spyre.layernormnorm.__name__)

    def inner_fn(index):
        loaded_inputs = [
            x.make_loader()(index),
            mean.make_loader()(index),
            norm_mean.make_loader()(index),
        ]
        if weight is not None:
            loaded_inputs.append(weight.make_loader()(index[-1:]))
        if bias is not None:
            loaded_inputs.append(bias.make_loader()(index[-1:]))
        return fn(*loaded_inputs)

    pw = Pointwise.create(
        device=x.get_device(),
        dtype=x.get_dtype(),
        inner_fn=inner_fn,
        ranges=x.get_size(),
        origin_node=x.get_origin_node(),
        traceback=x.get_traceback(),
    )
    pw.realize()
    return pw

```

For exx2:
```
@register_spyre_lowering(torch.ops.spyre.exx2)
def lower_exx2(x, exx2Scale, useZeroMean):
    kwargs = lowering._make_reduction_inner(
        x, axis=[-1], keepdims=True, dtype=x.dtype, override_return_dtype=None
    )
    op_info = {
        "constants": {
            "exx2scale": exx2Scale,
            "useZeroMean": useZeroMean,
        }
    }
    result = SpyreReduction.create(
        reduction_type="exx2",
        input_node=x,
        device=x.get_device(),
        dst_dtype=x.get_dtype(),
        src_dtype=x.get_dtype(),
        inner_fn=kwargs["inner_fn"],
        ranges=x.get_size()[:-1] + [get_elem_in_stick(x.get_dtype())],
        reduction_ranges=kwargs["reduction_ranges"],
        op_info=op_info,
    )
    result.realize()
    return result
```

For layernorm_scale:
```
@register_spyre_lowering(torch.ops.spyre.layernormscale)
def lower_layernormscale(x, eps):
    fn = lowering.ops_wrapper(torch.ops.spyre.layernormscale.__name__)

    def inner_fn(index):
        return fn(x.make_loader()(index), eps)

    pw = Pointwise.create(
        device=x.get_device(),
        dtype=x.get_dtype(),
        inner_fn=inner_fn,
        ranges=x.get_size(),
        origin_node=x.get_origin_node(),
        traceback=x.get_traceback(),
    )
    pw.realize()
    return pw
```