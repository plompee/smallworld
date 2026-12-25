import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { Heap } from "../src/heap.ts";
import { exactSearch, fromBytes, recall, SmallWorld } from "../src/index.ts";
import type { Step } from "../src/index.ts";

function randomVectors(count: number, dimensions: number, seed = 1): Float32Array[] {
  let state = seed;
  const next = () => (state = (state * 48271) % 2147483647) / 2147483647 - 0.5;
  const flat = Int8Array.from({ length: count * dimensions }, () => Math.round(next() * 254) || 1);
  return fromBytes(flat, dimensions);
}

function build(vectors: Float32Array[], options = {}): SmallWorld {
  const index = new SmallWorld(vectors[0]!.length, options);
  for (const v of vectors) index.add(v);
  return index;
}

const nouns = fromBytes(new Int8Array(readFileSync(new URL("../data/demo-2400x128.i8", import.meta.url)).buffer), 128);

test("the heap always gives the lowest key first", () => {
  const heap = new Heap();
  const keys = Array.from({ length: 500 }, (_, i) => (i * 7919) % 503);
  keys.forEach((key, id) => heap.push(id, key));
  const out: number[] = [];
  while (heap.size) out.push(keys[heap.pop()]!);
  assert.deepEqual(out, [...keys].sort((a, b) => a - b));
});

test("an empty index finds nothing, and one point finds itself", () => {
  const index = new SmallWorld(3);
  assert.deepEqual(index.search([1, 0, 0]), []);
  index.add([0, 2, 0]);
  assert.deepEqual(index.search([0, 1, 0]), [{ id: 0, distance: 0 }]);
});

test("a wide enough search matches exact search", () => {
  const vectors = randomVectors(300, 8);
  const index = build(vectors);
  for (const query of randomVectors(20, 8, 99)) {
    const found = index.search(query, 10, 300).map((h) => h.id);
    assert.deepEqual(found, exactSearch(vectors, query, 10).map((h) => h.id));
  }
});

test("on real word embeddings it finds over 95% of neighbours", () => {
  const index = build(nouns);
  let total = 0;
  for (let i = 0; i < 200; i++) total += recall(index.search(nouns[i * 12]!, 10, 50), exactSearch(nouns, nouns[i * 12]!, 10));
  assert.ok(total / 200 > 0.95, `recall was ${total / 200}`);
});

test("a wider search never compares fewer points", () => {
  const index = build(nouns.slice(0, 1000));
  const cost = (width: number) => {
    const before = index.comparisons;
    index.search(nouns[5]!, 5, width);
    return index.comparisons - before;
  };
  assert.ok(cost(10) < cost(50) && cost(50) < cost(200));
});

test("every point can be reached, even in tight clusters", () => {
  // 20 tight groups far apart: the case that breaks simple neighbour graphs.
  const centres = randomVectors(20, 16);
  const noise = randomVectors(600, 16, 5);
  const vectors = noise.map((n, i) => n.map((v, d) => centres[i % 20]![d]! + v * 0.01));
  const index = build(vectors);
  const seen = new Set([0]);
  for (const id of seen) for (const next of index.neighbours(id, 0)!) seen.add(next);
  assert.equal(seen.size, 600);
});

test("no point has more links than allowed, and none links to itself", () => {
  const index = build(nouns.slice(0, 800), { links: 6 });
  for (let id = 0; id < index.size; id++)
    for (let layer = 0; layer < index.layers; layer++) {
      const list = index.neighbours(id, layer);
      if (!list) continue;
      assert.ok(list.length <= (layer === 0 ? 12 : 6));
      assert.ok(!list.includes(id));
      assert.equal(new Set(list).size, list.length);
      for (const other of list) assert.ok(index.neighbours(other, layer), "links stay on their layer");
    }
});

test("the same seed builds the same graph", () => {
  const a = build(nouns.slice(0, 300), { seed: 4 });
  const b = build(nouns.slice(0, 300), { seed: 4 });
  for (let id = 0; id < 300; id++) assert.deepEqual(a.neighbours(id, 0), b.neighbours(id, 0));
});

test("steps report the whole walk, from the top layer down", () => {
  const index = build(nouns.slice(0, 1000));
  const steps: Step[] = [];
  const hits = index.search(nouns[7]!, 5, 20, (step) => steps.push(step));
  assert.equal(steps[0]!.layer, index.layers - 1);
  assert.equal(steps.at(-1)!.layer, 0);
  steps.forEach((step, i) => i && assert.ok(step.layer <= steps[i - 1]!.layer));
  const checked = new Set(steps.flatMap((step) => step.checked));
  for (const hit of hits) assert.ok(checked.has(hit.id));
});

test("bad input is refused", () => {
  const index = new SmallWorld(3);
  assert.throws(() => index.add([1, 2]), /Expected 3 numbers/);
  assert.throws(() => index.add([0, 0, 0]), /not all zeros/);
  assert.throws(() => index.add([1, NaN, 0]), /finite/);
  assert.throws(() => new SmallWorld(0), RangeError);
  assert.throws(() => new SmallWorld(3, { links: 1 }), RangeError);
  assert.equal(index.size, 0);
});
