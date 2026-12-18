# cuDNN

```@meta
CurrentModule = cuDNN
```

cuDNN.jl provides generated C bindings, a graph frontend, and operations on `CuArray` values
built on top of them.

## Structure

- `libcudnn.jl` contains the generated C API.
- `backend.jl` manages generic backend descriptors.
- `graph/` defines `Graph`, `Tensor`, operation factories, plan selection, and execution.
- `ops/` defines the Julia-facing attention, convolution, pooling, and batch-normalization
  APIs.
- `legacy/` contains fixed-function compatibility wrappers.

Public operations use Julia array order: spatial dimensions, channels, then batch. Graph
tensors record any ordering required by cuDNN.

## Graphs

Create a `Graph`, add tensors and operations, then call `build!` and `execute!`. `Tensor`
objects contain metadata; `execute!` binds them to arrays or scalar values.

`build!` validates and lowers the graph, queries cuDNN heuristics, and selects an execution
plan. `deterministic`, `math_mode`, and `max_workspace` constrain plan selection.
`is_supported` performs the same build and returns a boolean. `autotune!(graph, bindings)`
instead times every plan that satisfies the constraints on the given bindings, overwriting
the outputs, and keeps the fastest.

`cached_graph` caches plans and unsupported configurations per cuDNN handle. When a handle
is destroyed, e.g. by `CUDA.reclaim()`, a handle created later on the same context reuses
its cache.
`graph_unsupported` identifies errors suitable for an equivalent fallback.

## Operations

- `attention!` and `attention_backward!` implement fused SDPA for
  `(head_dim, heads, sequence, batch)` tensors, including causal masks (top-left or
  bottom-right aligned), sliding windows and other diagonal bands, and sequence-length
  masks, and for packed variable-length sequences in `(head_dim, heads, tokens)` arrays.
- `convolution!` and its gradient methods support grouped and asymmetric convolutions,
  optional bias and residual inputs, and pointwise activation. `cuDNN.autotune!(true)`
  makes them select their engine by timing the candidates, which pays off when the same
  shapes are used many times, as when training a model.
- `maxpool!`, `meanpool!`, `∇maxpool!`, and `∇meanpool!` use the fixed-function API, which
  is faster, for symmetric padding, and graph resampling for asymmetric padding.
- `batchnorm_training!`, `batchnorm_inference!`, and `batchnorm_gradient!` implement spatial
  batch normalization with the fixed-function API. The graph API only supports batch
  normalization in fused, channels-last training patterns.

Support predicates report whether an operation can handle its arguments. For operations
implemented with graphs, they build and cache a plan without executing it.

## Compatibility

Fixed-function compatibility wrappers and tests live under `src/legacy` and `test/legacy`.
The graph and operation layers do not depend on them. Softmax, dropout, and RNN remain
outside `legacy`.

The fixed-function convolution wrappers (`cudnnConvolutionForward` and its gradients) are
superseded by `convolution!`. They remain until cuDNN.jl 7 because NNlib 0.9.34 to 0.9.45
use them.

## Debugging

Start Julia with `JULIA_DEBUG=cuDNN`, or call `cuDNN.enable_logging()`, to report cuDNN's
API traces and failure explanations through Julia's logging system. Refer to the
[Logging](@ref) section for details.

## Public

```@autodocs
Modules = [cuDNN]
Private = false
```

## Private

```@autodocs
Modules = [cuDNN]
Public = false
```
