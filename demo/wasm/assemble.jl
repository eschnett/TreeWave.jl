# Pack the module, Whisk's loader and the page into one HTML file that opens
# with a double click: julia assemble.jl
using Base64
cd(@__DIR__)
script(path) = replace(read(path, String), "</script" => "<\\/script")
page = read("page/index.html", String)
module64 = base64encode(read(`gzip -9 -c out/demo.wasm`))
# Chrome starts only plain workers from a page opened as a file, so Whisk's loader
# loses its module syntax; the one use of `import.meta` is in a class not used here.
loader = replace(script("out/whisk.mjs"), r"^export "m => "",
                 "import.meta.url" => "''")
for (mark, text) in ("/*LOADER*/" => loader,
                     "/*WORKER*/" => script("page/worker.js"),
                     "/*MODULE*/" => module64)
    count(mark, page) == 1 || error("$mark must occur once in the page")
    global page = join(split(page, mark), text)
end
write("treewave-demo.html", page)
size = round(filesize("treewave-demo.html") / 1e6; digits=1)
println("treewave-demo.html, ", size, " MB")
