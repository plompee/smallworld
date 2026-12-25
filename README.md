# Smallworld

Vector search from scratch in TypeScript, and a map where you can watch it search.

"Find things that mean something similar" is behind semantic search, recommendations and most AI chatbots that answer from documents. Each item is turned into a list of numbers, and similar items get similar numbers. The hard part is finding the nearest ones without comparing against everything. Smallworld does that with an HNSW graph, the method behind many vector databases, written here with no dependencies.

![The demo: a search for "violin" starts at "hose", makes a few long hops across the map, then closes in on fiddle, cello and flute](docs/demo.png)

**Try it:** download the repository and open `web/index.html`. There is nothing to install. The index is built in your browser from 2,400 words, and every line you see is a link the search really followed.

## Results

19,500 nouns in 128 dimensions, 500 queries that are not in the index, looking for the 10 nearest. Checking every vector takes 6.9 ms.

| Search width | True neighbours found | Vectors compared | Median time |
|---|---|---|---|
| 10 | 86.7% | 232 | 0.19 ms |
| 20 | 94.7% | 343 | 0.42 ms |
| **50 (default)** | **98.7%** | **647** | **0.65 ms** |
| 100 | 99.6% | 1,101 | 1.23 ms |
| 200 | 99.9% | 1,909 | 1.86 ms |

At the default setting it compares 3% of the vectors and is about ten times faster than checking them all. The gap widens as the data grows:

| Vectors | Compared by the search | Search | Checking all |
|---|---|---|---|
| 1,200 | 483 | 0.26 ms | 0.40 ms |
| 2,400 | 557 | 0.33 ms | 0.80 ms |
| 4,800 | 596 | 0.41 ms | 1.60 ms |
| 9,600 | 624 | 0.50 ms | 3.32 ms |
| 19,500 | 647 | 0.55 ms | 6.59 ms |

Sixteen times more data needs only a third more comparisons. For about a thousand vectors or fewer, checking everything is simple and nearly as fast.

Measured with Node.js 22 on a 4-core 2.6 GHz Xeon virtual machine, using one thread. Times vary between runs, even here: the same search took 0.65 ms in the first table and 0.55 ms in the second. Recall and comparison counts are the same every time. Run `npm run bench` to repeat it; raw numbers are in `results/bench.json`.

## Use it

```ts
import { SmallWorld } from "./src/index.ts";

const index = new SmallWorld(3);
index.add([1, 0, 0]); // id 0
index.add([0, 1, 0]); // id 1
index.search([0.9, 0.1, 0], 1); // [{ id: 0, distance: 0.006 }]
```

`search(query, k, width)` takes a width: higher finds more of the true neighbours and takes longer. A fourth argument is called at every step of the walk, which is how the demo draws it.

You need Node.js 22.18 or newer, which runs TypeScript directly.

```bash
npm install
npm test          # 10 tests
npm run bench     # the tables above, about a minute
npm run build     # rebuilds web/app.js
```

## How it works

1. Every point is linked to a few of its neighbours. To search, start somewhere and keep moving to whichever neighbour is closest to the target.
2. That alone would take many small steps, so some points also sit on sparser layers above, with longer links. The search crosses the map up there, then drops down for the last part. In the demo these are the thick lines.
3. A greedy walk can stop at a dead end. The search therefore keeps the best `width` candidates open, and stops only when nothing unexplored is closer than the worst of them.

The part I find most interesting is choosing the links (`pickSpread` in `src/smallworld.ts`). Linking each point to its closest neighbours sounds right, but it fails: tight clusters link only to themselves, and the search cannot get in or out. Instead, a neighbour is skipped when an already chosen one is closer to it than the new point is. That keeps links pointing in different directions. One test builds 20 tight clusters and checks that every point can still be reached.

The algorithm is by [Malkov and Yashunin (2016)](https://arxiv.org/abs/1603.09320).

## Limits

- Vectors can be added but not deleted or saved to disk. The index lives in memory.
- It compares by cosine similarity only.
- It is a readable implementation, not a replacement for libraries such as [hnswlib](https://github.com/nmslib/hnswlib), which use compiled code.

## Data

The words and definitions come from [WordNet 3.0](https://wordnet.princeton.edu/) (Princeton University, licence in `data/WORDNET-LICENSE`). The vectors were made with [nomic-embed-text-v1.5](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5) from each word and its definition, then cut to 128 numbers. `tools/embed.py` shows how.

## License

MIT for the code.
