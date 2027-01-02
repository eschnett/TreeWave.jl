# TreeWave on TreeAMR in a web browser

A proof of concept: TreeWave evolves the scalar wave equation on
[TreeAMR](https://github.com/eschnett/TreeAMR.jl)'s adaptive mesh, compiled to WebAssembly with
[Whisk](https://github.com/SimonDanisch/Whisk.jl) and drawn while it runs.

**To run it**, build `treewave-demo.html` (below) and open it in Chrome or Edge, version 137 or later
(tested with Chrome 159 on macOS). It is one file, and needs neither a server,
nor a network, nor Julia. Firefox and Safari are not supported by Whisk yet.

Click the picture to drop a pulse. The lines are TreeAMR's blocks of 8×8 cells.
The page is light or dark as the system is, unless *Appearance* says otherwise.

## Where the output goes

Nothing is written to files by itself. The solution lives in the module's own
memory; after every few steps the program samples `u` on a 640×640 picture and
lists the blocks, and the page reads both and draws them. Three buttons save to
the browser's download folder:

- **Save image**: the picture with the mesh, as PNG.
- **Save data**: every stored point, `x, y, level, u, dudt`, as CSV.
- **Record video**: what is drawn until the button is pressed again, as WebM.

TreeAMR's HDF5 checkpoints are not available: the module has no HDF5 library.

## What is in it

| File | |
|---|---|
| `src/demo.jl` | the program: its own time loop (RK4) around TreeWave's right-hand side, initial pulse and refinement criterion, and the functions the page calls |
| `src/hostkernels.jl` | runs KernelAbstractions kernels as plain Julia loops in place of PoCL, by overriding KernelAbstractions' CPU launch |
| `src/warmup.jl` | exercises the program during the build; what it does not reach is not in the module |
| `src/check.jl` | a fixed run in native Julia; open the page with `#check` at the end of its address to get the same numbers from the module |
| `page/` | the page and the worker the module runs in |
| `build.jl`, `assemble.jl` | the two build steps |

TreeAMR is the registered version (0.4.6, the first that can be compiled ahead of time) and TreeWave is
this checkout, both unmodified. TreeWave's drivers integrate with OrdinaryDiffEq; the demo has its own RK4 so
that it can advance a few steps at a time.

## Building it

`treewave-demo.html` is not in the repository, being 4 MB of compiled code. All
commands run in this directory. The first step needs Linux on x86-64 and Julia 1.13.5 (Whisk has runtimes for
1.13.5, 1.13.4 and 1.12.7), and takes a few minutes:

```bash
julia +1.13.5 --project=whisk -e 'using Pkg; Pkg.add(url="https://github.com/SimonDanisch/Whisk.jl", rev="f081f08ca088936b747aecd7e3ae340d90c9f867")'
```

```bash
julia +1.13.5 --project=. -e 'using Pkg; Pkg.instantiate()'
```

```bash
julia +1.13.5 -t 6 --project=whisk build.jl
```

The second packs `out/demo.wasm`, Whisk's loader and the page into
`treewave-demo.html`, on any machine:

```bash
julia assemble.jl
```

## Limits

- The compiled module contains paths of the machine that built it, home
  directory included.
- One thread: no WebAssembly compiler for Julia has more yet.
- A method that the warm-up did not reach stops the module, and the page says so.
  After a change to `src/demo.jl`, extend `src/warmup.jl` to cover it.
