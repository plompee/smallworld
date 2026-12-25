/**
 * Compares the index with checking every vector: node tools/bench.ts
 *
 * Uses 20,000 nouns embedded in 128 dimensions. 500 of them are held back as
 * queries, so the search never looks for a point that is already in the index.
 */
import { readFileSync, writeFileSync } from "node:fs";
import { exactSearch, fromBytes, recall, SmallWorld } from "../src/index.ts";

const K = 10;
const file = new URL("../data/nouns-20000x128.i8", import.meta.url);
const all = fromBytes(new Int8Array(readFileSync(file)), 128);
const queries = all.slice(0, 500);
const pool = all.slice(500);

function measure(vectors: Float32Array[], widths: number[]) {
  const index = new SmallWorld(128);
  const started = performance.now();
  for (const v of vectors) index.add(v);
  const buildSeconds = (performance.now() - started) / 1000;

  for (const q of queries.slice(0, 50)) exactSearch(vectors, q, K); // warm up
  const exactTimes: number[] = [];
  const truth = queries.map((q) => {
    const at = performance.now();
    const hits = exactSearch(vectors, q, K);
    exactTimes.push(performance.now() - at);
    return hits;
  });
  const exactMs = exactTimes.sort((a, b) => a - b)[250]!;

  const rows = widths.map((width) => {
    for (let round = 0; round < 3; round++) for (const q of queries) index.search(q, K, width); // warm up
    const before = index.comparisons;
    const times: number[] = [];
    let found = 0;
    queries.forEach((q, i) => {
      const at = performance.now();
      const hits = index.search(q, K, width);
      times.push(performance.now() - at);
      found += recall(hits, truth[i]!);
    });
    times.sort((a, b) => a - b);
    return {
      width,
      recall: found / queries.length,
      comparisons: (index.comparisons - before) / queries.length,
      medianMs: times[250]!,
      p99Ms: times[495]!,
    };
  });
  return { size: vectors.length, buildSeconds, exactMs, rows };
}

const main = measure(pool, [10, 20, 50, 100, 200]);
console.log(`${main.size} vectors, built in ${main.buildSeconds.toFixed(1)} s. Checking all: ${main.exactMs.toFixed(2)} ms`);
console.table(main.rows.map((r) => ({
  width: r.width, "recall@10": r.recall.toFixed(3), "vectors compared": Math.round(r.comparisons),
  "median ms": r.medianMs.toFixed(3), "p99 ms": r.p99Ms.toFixed(3),
})));

const growth = [1200, 2400, 4800, 9600, 19500].map((n) => {
  const { size, exactMs, rows } = measure(pool.slice(0, n), [50]);
  return { size, exactMs, ...rows[0]! };
});
console.table(growth.map((r) => ({
  vectors: r.size, "recall@10": r.recall.toFixed(3), "vectors compared": Math.round(r.comparisons),
  "median ms": r.medianMs.toFixed(3), "checking all, ms": r.exactMs.toFixed(3),
})));

const out = new URL("../results/bench.json", import.meta.url);
writeFileSync(out, JSON.stringify({ node: process.version, main, growth }, null, 2) + "\n");
