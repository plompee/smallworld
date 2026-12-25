import { Heap } from "./heap.ts";
import { normalise } from "./vectors.ts";

export interface Options {
  /** Links each point keeps on every upper layer (twice as many on the bottom one). */
  links?: number;
  /** How many candidates to consider while adding a point. Higher is slower and better. */
  buildWidth?: number;
  /** Seed for the random layer heights, so that a build can be repeated exactly. */
  seed?: number;
}

export interface Hit {
  id: number;
  /** Cosine distance: 0 means the same direction, 2 means opposite. */
  distance: number;
}

/** One moment of a search, for drawing it. */
export interface Step {
  layer: number;
  /** The point whose links are being followed. */
  at: number;
  /** Points compared with the query for the first time in this step. */
  checked: number[];
}

/**
 * Approximate nearest neighbour search with a Hierarchical Navigable Small World
 * graph (Malkov and Yashunin, 2016, https://arxiv.org/abs/1603.09320).
 *
 * Every point is linked to some of its neighbours. A search starts at a fixed
 * point and keeps stepping to whichever neighbour is closest to the query. A
 * few points also exist on sparser layers above, which act like motorways: the
 * search crosses the map up there first and comes down for the last part.
 */
export class SmallWorld {
  readonly dimensions: number;
  readonly links: number;
  readonly buildWidth: number;
  private readonly vectors: Float32Array[] = [];
  /** graph[id][layer] lists the ids that `id` links to on that layer. */
  private readonly graph: number[][][] = [];
  private entry = -1;
  private random: number;
  /** visited[id] === round means already seen in the current search. */
  private visited = new Uint32Array(1024);
  private round = 0;
  /** Distances computed since the index was created. The benchmark reads this. */
  comparisons = 0;

  constructor(dimensions: number, { links = 12, buildWidth = 100, seed = 1 }: Options = {}) {
    if (!Number.isInteger(dimensions) || dimensions < 1) throw new RangeError("dimensions must be a positive integer");
    if (!Number.isInteger(links) || links < 2) throw new RangeError("links must be an integer of at least 2");
    this.dimensions = dimensions;
    this.links = links;
    this.buildWidth = Math.max(buildWidth, links);
    this.random = seed >>> 0;
  }

  get size(): number {
    return this.vectors.length;
  }

  get layers(): number {
    return this.entry < 0 ? 0 : this.graph[this.entry]!.length;
  }

  /** Links of a point on one layer, or undefined if it is not on that layer. */
  neighbours(id: number, layer: number): readonly number[] | undefined {
    return this.graph[id]?.[layer];
  }

  /** Add a vector and return its id. Ids count up from 0. */
  add(vector: ArrayLike<number>): number {
    const point = this.prepare(vector);
    const id = this.vectors.length;
    const top = this.randomLayer();
    this.vectors.push(point);
    this.graph.push(Array.from({ length: top + 1 }, () => []));
    if (this.visited.length <= id) {
      const larger = new Uint32Array(this.visited.length * 2);
      larger.set(this.visited);
      this.visited = larger;
    }
    if (this.entry < 0) {
      this.entry = id;
      return id;
    }

    const highest = this.layers - 1;
    let start: Hit[] = [{ id: this.entry, distance: this.distance(point, this.entry) }];
    for (let layer = highest; layer > top; layer--) start = this.explore(point, start, 1, layer);
    for (let layer = Math.min(top, highest); layer >= 0; layer--) {
      start = this.explore(point, start, this.buildWidth, layer);
      const chosen = this.pickSpread(start, this.links);
      this.graph[id]![layer] = chosen.map((hit) => hit.id);
      for (const hit of chosen) this.linkBack(hit.id, id, layer);
    }
    if (top > highest) this.entry = id;
    return id;
  }

  /**
   * Find the k nearest points. `width` is how many candidates to keep in play:
   * more finds more of the true neighbours and takes longer.
   */
  search(query: ArrayLike<number>, k = 10, width = 50, onStep?: (step: Step) => void): Hit[] {
    const q = this.prepare(query);
    if (this.entry < 0) return [];
    let start: Hit[] = [{ id: this.entry, distance: this.distance(q, this.entry) }];
    onStep?.({ layer: this.layers - 1, at: this.entry, checked: [this.entry] });
    for (let layer = this.layers - 1; layer > 0; layer--) start = this.explore(q, start, 1, layer, onStep);
    return this.explore(q, start, Math.max(width, k), 0, onStep).slice(0, k);
  }

  /** The walk itself: best-first search on one layer. Returns hits, nearest first. */
  private explore(q: Float32Array, start: Hit[], width: number, layer: number, onStep?: (step: Step) => void): Hit[] {
    this.round++;
    const toVisit = new Heap(); // nearest on top
    const best = new Heap(); // furthest on top, by storing negative distances
    for (const { id, distance } of start) {
      this.visited[id] = this.round;
      toVisit.push(id, distance);
      best.push(id, -distance);
    }
    while (toVisit.size > 0) {
      const distance = toVisit.topKey;
      // Nothing left to visit is closer than the worst result we keep: stop.
      if (distance > -best.topKey && best.size >= width) break;
      const at = toVisit.pop();
      const checked: number[] = [];
      for (const next of this.graph[at]![layer]!) {
        if (this.visited[next] === this.round) continue;
        this.visited[next] = this.round;
        const d = this.distance(q, next);
        checked.push(next);
        if (best.size < width || d < -best.topKey) {
          toVisit.push(next, d);
          best.push(next, -d);
          if (best.size > width) best.pop();
        }
      }
      onStep?.({ layer, at, checked });
    }
    const hits: Hit[] = [];
    while (best.size > 0) {
      const distance = -best.topKey;
      hits.push({ id: best.pop(), distance });
    }
    return hits.reverse();
  }

  /**
   * Choose links that point in different directions. A candidate is skipped if
   * it is closer to a link already chosen than to the point itself, because the
   * search can get there through that link. Without this rule, tight clusters
   * link only to themselves and the search gets stuck inside them.
   */
  private pickSpread(candidates: Hit[], count: number): Hit[] {
    const chosen: Hit[] = [];
    for (const candidate of candidates) {
      if (chosen.length >= count) break;
      const vector = this.vectors[candidate.id]!;
      if (chosen.every((other) => this.distance(vector, other.id) > candidate.distance)) chosen.push(candidate);
    }
    return chosen;
  }

  private linkBack(from: number, to: number, layer: number): void {
    const list = this.graph[from]![layer]!;
    list.push(to);
    const limit = layer === 0 ? this.links * 2 : this.links;
    if (list.length <= limit) return;
    const vector = this.vectors[from]!;
    const hits = list.map((id) => ({ id, distance: this.distance(vector, id) }));
    hits.sort((a, b) => a.distance - b.distance);
    this.graph[from]![layer] = this.pickSpread(hits, limit).map((hit) => hit.id);
  }

  private prepare(vector: ArrayLike<number>): Float32Array {
    if (vector.length !== this.dimensions)
      throw new RangeError(`Expected ${this.dimensions} numbers, got ${vector.length}`);
    return normalise(vector);
  }

  private distance(q: Float32Array, id: number): number {
    this.comparisons++;
    const v = this.vectors[id]!;
    let dot = 0;
    for (let i = 0; i < q.length; i++) dot += q[i]! * v[i]!;
    return 1 - dot;
  }

  /** Most points get layer 0. Each layer above holds about 1/links of the one below. */
  private randomLayer(): number {
    // mulberry32, a tiny seeded random number generator
    this.random = (this.random + 0x6d2b79f5) >>> 0;
    let t = this.random;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    const uniform = (((t ^ (t >>> 14)) >>> 0) + 1) / 4294967297;
    return Math.floor(-Math.log(uniform) / Math.log(this.links));
  }
}
