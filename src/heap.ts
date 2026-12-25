/** A small binary heap. The item with the lowest key is always on top. */
export class Heap {
  private ids: number[] = [];
  private keys: number[] = [];

  get size(): number {
    return this.ids.length;
  }

  /** Key of the top item. Only meaningful when size > 0. */
  get topKey(): number {
    return this.keys[0]!;
  }

  push(id: number, key: number): void {
    const { ids, keys } = this;
    let at = ids.length;
    // Move parents down until the new item's place is found.
    while (at > 0) {
      const parent = (at - 1) >> 1;
      if (keys[parent]! <= key) break;
      ids[at] = ids[parent]!;
      keys[at] = keys[parent]!;
      at = parent;
    }
    ids[at] = id;
    keys[at] = key;
  }

  pop(): number {
    const { ids, keys } = this;
    const top = ids[0]!;
    const id = ids.pop()!;
    const key = keys.pop()!;
    const size = ids.length;
    if (size > 0) {
      let at = 0;
      for (;;) {
        let child = 2 * at + 1;
        if (child >= size) break;
        if (child + 1 < size && keys[child + 1]! < keys[child]!) child++;
        if (keys[child]! >= key) break;
        ids[at] = ids[child]!;
        keys[at] = keys[child]!;
        at = child;
      }
      ids[at] = id;
      keys[at] = key;
    }
    return top;
  }
}
