// Runs the Julia module off the page's main thread. `instantiate` is Whisk's
// loader. The page sends commands; the worker steps the solver, and sends a
// frame whenever the page has drawn the last one.
let julia, ex, playing = false, rate = 0.12, width = 640, drawn = true, last = 0, owed = 0, stepMs = 2, dt = 1e-3;

const view = (Type, pointer, length) =>
  new Type(ex.memory.buffer, Number(pointer), length).slice();

function frame() {
  const nblocks = Number(ex.demo_render(BigInt(width)));
  const info = view(Float64Array, ex.demo_info_ptr(), 8);
  const raster = view(Float32Array, ex.demo_raster_ptr(), width * width);
  const blocks = view(Float32Array, ex.demo_blocks_ptr(), 4 * nblocks);
  dt = info[7];                 // before the buffers go to the page
  drawn = false;
  postMessage({ type: 'frame', info, raster, blocks, width, stepMs, memory: ex.memory.buffer.byteLength },
              [info.buffer, raster.buffer, blocks.buffer]);
}

function tick() {
  if (!playing) return;
  const now = performance.now();
  if (drawn) {
    // as much simulated time as has passed on the clock, but never more than
    // about 30 ms of work, so that the picture keeps moving
    owed = Math.min(owed + rate * (now - last) / 1000, 0.05);
    last = now;
    let n = Math.floor(owed / dt), done = 0;
    const start = performance.now();
    while (done < n && performance.now() - start < 30) { ex.demo_advance(1n); done++; }
    if (done) {
      stepMs = 0.9 * stepMs + 0.1 * (performance.now() - start) / done;
      owed = Math.max(0, owed - done * dt);
      if (done < n) owed = 0;
      frame();
    }
  }
  setTimeout(tick, drawn ? 2 : 4);
}

const commands = {
  async load({ wasm }) {
    const t = performance.now();
    julia = await instantiate(wasm, { output: (fd, text) => postMessage({ type: 'output', text }) });
    ex = julia.exports;
    postMessage({ type: 'ready', ms: performance.now() - t });
  },
  init({ level, x, y, size }) {
    ex.demo_init(4n, BigInt(level), x, y, size);
    owed = 0; last = performance.now();
    frame();
  },
  pulse({ x, y, size, amplitude }) {
    ex.demo_pulse(x, y, size, amplitude);
    last = performance.now();
    frame();
  },
  play({ on }) { if (on && !playing) { playing = true; last = performance.now(); owed = 0; tick(); } playing = on; },
  rate({ value }) { rate = value; },
  drawn() { drawn = true; },
  points() {
    const n = Number(ex.demo_points());
    const data = view(Float64Array, ex.demo_points_ptr(), 5 * n);
    postMessage({ type: 'points', data, t: view(Float64Array, ex.demo_info_ptr(), 8)[0] }, [data.buffer]);
  },
  // The run of src/check.jl, to compare with native Julia.
  check() {
    const lines = [], keep = width;
    const report = (name) => {
      ex.demo_render(64n);
      const i = view(Float64Array, ex.demo_info_ptr(), 8);
      const sum = view(Float32Array, ex.demo_raster_ptr(), 64 * 64).reduce((a, b) => a + b, 0);
      lines.push([name, i[0], i[1], i[2], i[4], i[5], i[6], 'sum', sum].join(' '));
    };
    const timed = (f) => { const t = performance.now(); f(); return ((performance.now() - t) / 200).toFixed(2); };
    ex.demo_init(4n, 4n, 0.5, 0.5, 0.04); report('init');
    const a = timed(() => ex.demo_advance(200n)); report('run');
    ex.demo_pulse(0.3, 0.3, 0.04, 1.0); report('pulse');
    const b = timed(() => ex.demo_advance(200n)); report('run');
    lines.push(`ms per step: ${a} ${b}`);
    width = keep;
    postMessage({ type: 'check', lines });
  },
};

onmessage = async ({ data }) => {
  try { await commands[data.type](data); }
  catch (error) { playing = false; postMessage({ type: 'error', text: String(error) }); }
};
