import { exactSearch, fromBytes, recall, SmallWorld } from "../src/index.ts";
import type { Hit, Step } from "../src/index.ts";
import bytes from "../data/demo-2400x128.i8";
import rows from "../data/demo.json" with { type: "json" };

type Row = [word: string, group: string, meaning: string, x: number, y: number];
const words = rows as Row[];
const vectors = fromBytes(new Int8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength), 128);
const index = new SmallWorld(128, { links: 8, buildWidth: 60 });
const WIDTHS = [10, 15, 25, 50, 100, 200];
const RESULTS = 8;
const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const canvas = $<HTMLCanvasElement>("map");
const pen = canvas.getContext("2d")!;
const INK = "#eef5ec", DOT = "#6d9c8e", WALK = "#ffd23f";

let query = -1;
let steps: Step[] = [];
let from: number[] = []; // from[i]: the word whose link led to step i
let shown = 0; // how many steps have been drawn so far
let hits: Hit[] = [];
let hovered = -1;
let frame = 0;

/** Where a word sits on the canvas, leaving a margin for labels. */
function place(id: number): [number, number] {
  const w = canvas.clientWidth, h = canvas.clientHeight, margin = Math.min(48, w * 0.07);
  return [margin + words[id]![3] * (w - 2 * margin), margin + words[id]![4] * (h - 2 * margin)];
}

// Name each region after its group, at the point where that group is densest.
const regions = [...new Set(words.map((w) => w[1]))].map((group) => {
  const members = words.filter((w) => w[1] === group);
  const near = (a: Row) => members.filter((b) => Math.hypot(a[3] - b[3], a[4] - b[4]) < 0.08).length;
  const middle = members.reduce((best, w) => (near(w) > near(best) ? w : best));
  return { group, x: middle[3], y: middle[4] };
});

function draw(): void {
  const scale = devicePixelRatio || 1;
  const w = canvas.clientWidth, h = canvas.clientHeight;
  if (canvas.width !== Math.round(w * scale) || canvas.height !== Math.round(h * scale)) {
    canvas.width = Math.round(w * scale);
    canvas.height = Math.round(h * scale);
  }
  pen.setTransform(scale, 0, 0, scale, 0, 0);
  pen.clearRect(0, 0, w, h);
  const dot = (id: number, radius: number, colour: string) => {
    const [x, y] = place(id);
    pen.fillStyle = colour;
    pen.beginPath();
    pen.arc(x, y, radius, 0, 7);
    pen.fill();
  };
  const label = (text: string, x: number, y: number, size: number, colour: string) => {
    pen.font = `600 ${size}px "Gill Sans Nova", "Gill Sans", "Trebuchet MS", sans-serif`;
    const half = pen.measureText(text).width / 2;
    x = Math.max(half + 4, Math.min(w - half - 4, x));
    pen.textAlign = "center";
    pen.lineWidth = 4;
    pen.lineJoin = "round";
    pen.strokeStyle = "#0d3a33";
    pen.strokeText(text, x, y);
    pen.fillStyle = colour;
    pen.fillText(text, x, y);
  };

  for (let id = 0; id < index.size; id++) dot(id, 1.7, DOT);
  for (const { group, x, y } of regions) {
    const margin = Math.min(48, w * 0.07);
    label(group, margin + x * (w - 2 * margin), margin + y * (h - 2 * margin), 17, query < 0 ? INK : "#8fb5a8");
  }

  // Words the search has compared so far, then the links it followed.
  const walk = steps.slice(0, shown);
  for (const step of walk) for (const id of step.checked) dot(id, 2.6, INK);
  walk.forEach((step, i) => {
    const [x1, y1] = place(from[i]!), [x2, y2] = place(step.at);
    pen.strokeStyle = WALK;
    pen.globalAlpha = step.layer > 0 ? 0.95 : 0.55;
    pen.lineWidth = 1 + step.layer * 1.4;
    pen.beginPath();
    pen.moveTo(x1, y1);
    pen.lineTo(x2, y2);
    pen.stroke();
    pen.globalAlpha = 1;
  });
  for (const step of walk) if (step.layer > 0) dot(step.at, 4, WALK);
  if (walk.length) {
    const start = walk[0]!.at;
    dot(start, 5, WALK);
    if (start !== query) label(`start: ${words[start]![0]}`, ...above(start), 14, WALK);
  }
  if (query >= 0 && shown === steps.length) {
    const taken: [number, number][] = [place(query)];
    for (const hit of hits) {
      dot(hit.id, 4.5, WALK);
      const [x, y] = place(hit.id);
      // Skip a label that would land on another; the list has every result.
      if (taken.some(([a, b]) => Math.abs(a - x) < 62 && Math.abs(b - y) < 26)) continue;
      taken.push([x, y]);
      label(words[hit.id]![0], x, y - 9, 14, INK);
    }
  }
  if (query >= 0) {
    const [x, y] = place(query);
    pen.strokeStyle = INK;
    pen.lineWidth = 2;
    pen.beginPath();
    pen.arc(x, y, 9, 0, 7);
    pen.stroke();
    label(words[query]![0], x, y - 15, 19, INK);
  }
}

function above(id: number): [number, number] {
  const [x, y] = place(id);
  return [x, y - 10];
}

function report(): void {
  const walk = steps.slice(0, shown);
  const checked = walk.reduce((sum, step) => sum + step.checked.length, 0);
  $("checked").textContent = checked.toLocaleString("en-GB");
  $("of").textContent = `of ${words.length.toLocaleString("en-GB")} words checked`;
  const layer = walk.at(-1)?.layer ?? 0;
  $("stage").textContent = shown < steps.length
    ? layer > 0 ? `Layer ${layer}: few words, long links. Crossing the map.` : "Bottom layer: every word, short links. Closing in."
    : "Done. Yellow lines are the links it followed, white dots are the words it compared.";
}

function search(id: number): void {
  cancelAnimationFrame(frame);
  query = id;
  $<HTMLInputElement>("word").value = words[id]![0];
  $("error").textContent = "";
  const width = WIDTHS[$<HTMLInputElement>("width").valueAsNumber]!;
  $("width-value").textContent = `${width} candidates`;
  steps = [];
  // Ask for one more, because the nearest word to a word is itself.
  const trim = (list: Hit[]) => list.filter((hit) => hit.id !== id).slice(0, RESULTS);
  hits = trim(index.search(vectors[id]!, RESULTS + 1, width, (step) => steps.push(step)));
  // The search jumps between open ends, so remember which link found each word.
  const foundBy = new Map<number, number>();
  from = steps.map((step) => {
    const source = foundBy.get(step.at) ?? step.at;
    for (const next of step.checked) if (!foundBy.has(next)) foundBy.set(next, step.at);
    return source;
  });
  const truth = trim(exactSearch(vectors, vectors[id]!, RESULTS + 1));
  const found = Math.round(recall(hits, truth) * RESULTS);
  $("recall").textContent = `Checking every word gives the true top ${RESULTS}. This search found ${found} of them.`;
  $("results").replaceChildren();
  shown = calm ? steps.length : 0;
  tick();
}

function tick(): void {
  if (shown < steps.length) {
    // Slow on the upper layers, where each hop matters, then faster.
    shown += steps[Math.floor(shown)]!.layer > 0 ? 0.07 : Math.max(0.25, steps.length / 150);
    shown = Math.min(shown, steps.length);
  }
  const exact = shown;
  shown = Math.floor(shown);
  draw();
  report();
  if (shown === steps.length) return showResults();
  shown = exact;
  frame = requestAnimationFrame(tick);
}

function showResults(): void {
  $("results").replaceChildren(...hits.map((hit) => {
    const item = document.createElement("li"), button = document.createElement("button");
    const name = document.createElement("b"), meaning = document.createElement("span");
    name.textContent = words[hit.id]![0];
    meaning.textContent = words[hit.id]![2];
    button.type = "button";
    button.title = words[hit.id]![2];
    button.append(name, meaning);
    button.onclick = () => search(hit.id);
    item.append(button);
    return item;
  }));
}

function nearest(event: MouseEvent): number {
  const box = canvas.getBoundingClientRect();
  const x = event.clientX - box.left, y = event.clientY - box.top;
  let best = -1, least = 22;
  for (let id = 0; id < index.size; id++) {
    const [a, b] = place(id);
    const d = Math.hypot(a - x, b - y);
    if (d < least) [best, least] = [id, d];
  }
  return best;
}

canvas.onclick = (event) => {
  const id = nearest(event);
  if (id >= 0 && index.size === words.length) search(id);
};
canvas.onpointermove = (event) => {
  hovered = event.pointerType === "touch" ? -1 : nearest(event);
  const tip = $("hover");
  tip.hidden = hovered < 0;
  if (hovered < 0) return;
  const [x, y] = place(hovered);
  tip.textContent = words[hovered]![0];
  tip.style.left = `${x}px`;
  tip.style.top = `${y}px`;
};
canvas.onpointerleave = () => ($("hover").hidden = true);

const byName = new Map(words.map((row, id) => [row[0], id]));
$<HTMLFormElement>("form").onsubmit = (event) => {
  event.preventDefault();
  if (index.size < words.length) return;
  const text = $<HTMLInputElement>("word").value.trim().toLowerCase();
  const id = byName.get(text) ?? byName.get(text.replace(/s$/, ""));
  if (id === undefined) $("error").textContent = "That word is not on this map. Try an animal, a food, a plant or an object.";
  else search(id);
};
$<HTMLInputElement>("width").oninput = () => query >= 0 && search(query);
$("words").append(...words.map((row) => Object.assign(document.createElement("option"), { value: row[0] })));
addEventListener("resize", draw);

/** Build the index a slice at a time, so the map fills in instead of freezing. */
function build(): void {
  const until = performance.now() + 12;
  while (index.size < words.length && performance.now() < until) index.add(vectors[index.size]!);
  draw();
  $("checked").textContent = index.size.toLocaleString("en-GB");
  $("of").textContent = `of ${words.length.toLocaleString("en-GB")} words linked`;
  if (index.size < words.length) requestAnimationFrame(build);
  else setTimeout(() => query < 0 && search(byName.get("violin") ?? 0), calm ? 0 : 900);
}
build();
