// Run every export of the threadless_wasm example in Node, where no worker
// thread exists, and check the sum it returns.
//
//   cargo build --release -p moirai-parallel --example threadless_wasm \
//     --target wasm32-unknown-unknown
//   node scripts/wasm/threadless.mjs <target dir>/.../examples/threadless_wasm.wasm

import { readFileSync } from "node:fs";

const LEN = 4096;
const WANT = (LEN * (LEN - 1)) / 2;

const module = new WebAssembly.Module(readFileSync(process.argv[2]));
// The example's own functions; wasm-bindgen's helpers start with underscores.
const FAMILIES = WebAssembly.Module.exports(module)
  .filter(({ kind, name }) => kind === "function" && !name.startsWith("_"))
  .map(({ name }) => name);
if (FAMILIES.length === 0) {
  throw new Error("the module exports no operators");
}
// Dependencies import browser functions that these operations never call.
const imports = {};
for (const { module: from, name } of WebAssembly.Module.imports(module)) {
  (imports[from] ??= {})[name] = () => {
    throw new Error(`unexpected host call: ${from}.${name}`);
  };
}

let failures = 0;
for (const family of FAMILIES) {
  // A trap poisons the instance, so each family gets its own.
  const { exports } = new WebAssembly.Instance(module, imports);
  let outcome;
  try {
    outcome = exports[family]();
  } catch (error) {
    outcome = error.message;
  }
  const ok = outcome === WANT;
  failures += ok ? 0 : 1;
  console.log(`${ok ? "ok  " : "FAIL"} ${family}: ${outcome}`);
}
process.exit(failures === 0 ? 0 : 1);
