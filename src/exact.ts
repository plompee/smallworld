import { Heap } from "./heap.ts";
import type { Hit } from "./smallworld.ts";
import { normalise } from "./vectors.ts";

/** Compare the query with every vector. Slow, always right: the yardstick. */
export function exactSearch(vectors: readonly Float32Array[], query: ArrayLike<number>, k: number): Hit[] {
  const q = normalise(query);
  const best = new Heap(); // furthest on top, by storing negative distances
  for (let id = 0; id < vectors.length; id++) {
    const v = vectors[id]!;
    let dot = 0;
    for (let i = 0; i < q.length; i++) dot += q[i]! * v[i]!;
    const distance = 1 - dot;
    if (best.size < k || distance < -best.topKey) {
      best.push(id, -distance);
      if (best.size > k) best.pop();
    }
  }
  const hits: Hit[] = [];
  while (best.size > 0) {
    const distance = -best.topKey;
    hits.push({ id: best.pop(), distance });
  }
  return hits.reverse();
}

/** Share of the true nearest neighbours that were found. */
export function recall(found: readonly Hit[], truth: readonly Hit[]): number {
  const ids = new Set(found.map((hit) => hit.id));
  return truth.filter((hit) => ids.has(hit.id)).length / truth.length;
}
