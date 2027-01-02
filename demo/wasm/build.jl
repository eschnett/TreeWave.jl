# Compile src/demo.jl to WebAssembly with Whisk. Linux x86-64, Julia 1.13.5 or
# 1.13.4 or 1.12.7 (Whisk has a runtime for those). See README.md.
#
#     julia +1.13.5 -t 6 --project=whisk build.jl
using Whisk
cd(@__DIR__)
t = @elapsed wasm = Whisk.build("src/demo.jl", "out";
    exports=["demo_init", "demo_advance", "demo_pulse", "demo_render",
             "demo_points", "demo_raster_ptr", "demo_blocks_ptr",
             "demo_points_ptr", "demo_info_ptr"],
    warmup=read("src/warmup.jl", String), project=@__DIR__)
println("built ", wasm, ", ", round(filesize(wasm) / 1e6; digits=1), " MB, in ",
        round(Int, t), " s")
