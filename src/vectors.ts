/** Scale a vector to length 1, so that a dot product gives cosine similarity. */
export function normalise(vector: ArrayLike<number>): Float32Array {
  let sum = 0;
  for (let i = 0; i < vector.length; i++) sum += vector[i]! * vector[i]!;
  if (!Number.isFinite(sum) || sum === 0) throw new RangeError("A vector must be finite and not all zeros");
  const scale = 1 / Math.sqrt(sum);
  const out = new Float32Array(vector.length);
  for (let i = 0; i < out.length; i++) out[i] = vector[i]! * scale;
  return out;
}

/** Split a flat array of signed bytes, as stored in data/, into vectors. */
export function fromBytes(bytes: Int8Array, dimensions: number): Float32Array[] {
  if (bytes.length % dimensions !== 0) throw new RangeError("Length is not a multiple of the dimensions");
  const out: Float32Array[] = [];
  for (let at = 0; at < bytes.length; at += dimensions) out.push(normalise(bytes.subarray(at, at + dimensions)));
  return out;
}
