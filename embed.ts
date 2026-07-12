import { pipeline } from '@xenova/transformers';
import { Vector } from './types';

const embedder = await pipeline('feature-extraction', 'Xenova/all-MiniLM-L6-v2');

function cosineSim(a: Vector, b: Vector): number {
    let dot = 0;
    for (let i = 0; i < a.length; i++) dot += a[i] * b[i];
    return dot; // vectors are normalized, so dot product = cosine similarity
}

async function embed(text: string): Promise<Vector> {
  const output = await embedder(text, { pooling: 'mean', normalize: true });
  return Array.from(output.data); // plain array of numbers
}

const a = await embed('how do I get my money back');
const b = await embed('refund policy and processing time');
const c = await embed('the office cafeteria serves biryani on friday');

console.log('refund vs refund-ish:', cosineSim(a, b)); // expect high, ~0.6+
console.log('refund vs biryani:  ', cosineSim(a, c)); // expect low

export { embed, cosineSim };