# A fixed run in native Julia, whose numbers the page's `#check` must reproduce:
#
#     julia --project=demo/wasm demo/wasm/src/check.jl
include("demo.jl")
function report(name)
    demo_render(64)
    t, steps, blocks, _, level, peak, regrids = INFO
    println(name, " ", join((t, Int(steps), Int(blocks), Int(level), peak,
                             Int(regrids)), " "), " sum ", sum(Float64, RASTER))
end
include("warmup.jl")
demo_init(4, 4, 0.5, 0.5, 0.04)
report("init ")
t1 = @elapsed demo_advance(200)
report("run  ")
demo_pulse(0.3, 0.3, 0.04, 1.0)
report("pulse")
t2 = @elapsed demo_advance(200)
report("run  ")
# 200 steps, in milliseconds each
println("ms per step: ", round(5t1; digits=2), " ", round(5t2; digits=2))
