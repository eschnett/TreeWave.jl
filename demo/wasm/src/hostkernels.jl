# Run KernelAbstractions kernels as plain Julia loops, on one thread.
#
# A WebAssembly module has neither PoCL, the CPU backend of KernelAbstractions
# 0.10, nor a compiler. This file redirects every `CPU()` launch to a loop that
# is compiled ahead of time like any other Julia code. It is enough for kernels
# that use `@index(Global, …)` and `@Const`, which is all that TreeAMR and
# TreeWave use; local memory and `@synchronize` are not supported.
#
# It overrides methods of KernelAbstractions, which is fine in a program and
# would not be in a package. A package would define a backend type of its own instead
# (eschnett/TreeAMR.jl#86).
module HostKernels

import KernelAbstractions as KA

# What `@index` reads: the work-item's own index, rather than a device register.
struct HostLaunch{N}
    I::CartesianIndex{N}
    n::Int
end
@inline KA.validindex(ctx, ::HostLaunch) = true
@inline KA.global_cartesian(ctx, l::HostLaunch) = l.I
@inline KA.global_linear(ctx, l::HostLaunch) = l.n

@inline function item(f::F, I, n, args::A) where {F,A<:Tuple}
    Context = KA.CompilerMetadata{KA.NDIteration.DynamicSize,
                                  KA.NDIteration.NoDynamicCheck}
    ctx = Context(nothing, nothing; launch=HostLaunch(I, n))
    @inline f(ctx, args...)
    return nothing
end

# The first dimension is the inner loop, so that LLVM can vectorize it. The
# work-items of a launch are independent by KernelAbstractions' contract, which
# is what `ivdep` asserts.
function run(f::F, R::CartesianIndices{N}, args::A) where {F,N,A<:Tuple}
    row = R.indices[1]
    n = 0
    @inbounds for J in CartesianIndices(Base.tail(R.indices))
        @simd ivdep for i in 1:length(row)
            item(f, CartesianIndex(row[i], J), n + i, args)
        end
        n += length(row)
    end
    return nothing
end

function KA.launch_tuple(k::KA.Kernel{KA.POCLBackend}, args::Tuple;
                         ndrange=nothing, workgroupsize=nothing)
    R = KA.cartesian(something(ndrange, KA.static_ndrange(k)))
    isempty(R) || run(k.f, R, args)
    return nothing
end

# The two questions TreeAMR asks the CPU backend, which PoCL would answer.
KA.KI.max_work_group_size(::KA.POCLBackend)::Int = 4096
KA.KI.supports_float64(::KA.POCLBackend) = true

end
