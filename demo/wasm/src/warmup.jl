# Exercises the demo so that Whisk compiles every method it reaches: a module
# has no compiler, and a method that is missing ends it. So this covers every
# choice the page offers, and runs long enough for refined, coarsened and fully
# refined meshes.
for (roots, cap, width) in ((4, 1, 0.1), (4, 2, 0.06), (4, 3, 0.04), (4, 3, 0.1),
                            (4, 4, 0.03), (4, 4, 0.06))
    demo_init(roots, cap, 0.5, 0.5, width)
    demo_advance(60)
    demo_pulse(0.2, 0.7, width, 1.0)
    demo_advance(60)
    demo_pulse(0.01, 0.99, width, -1.0)
    demo_advance(40)
    demo_render(64)
    demo_points()
end
demo_init(4, 2, 0.31, 0.62, 0.1)
demo_advance(600)
demo_render(64)
# Random pulses, as a user would drop them, from a generator of our own so that
# every build sees the same ones.
let seed = 12345
    random() = (seed = (seed * 48271) % 2147483647) / 2147483647
    for run in 1:24
        cap = 2 + run % 3
        demo_init(4, cap, 0.5, 0.5, 0.03 + 0.07 * random())
        for _ in 1:8
            demo_advance(5 + floor(Int, 25 * 2^(cap - 2) * random()))
            demo_pulse(random(), random(), 0.03 + 0.07 * random(),
                       random() < 0.5 ? 1.0 : -1.0)
        end
        demo_render(64)
    end
end
demo_raster_ptr(); demo_blocks_ptr(); demo_points_ptr(); demo_info_ptr()
