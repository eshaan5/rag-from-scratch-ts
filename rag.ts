import { readFile } from 'node:fs/promises';
import { cosineSim, embed } from './embed';
import { Chunk } from './types';

const raw = await readFile('./docs.txt', 'utf-8');
const PINECONE: Chunk[] = await Promise.all(raw.split('\n').filter((line) => line.trim() !== '').map(async (line) => {
    const vector = await embed(line);
    return { text: line, vector };
}));

async function retrieve(question: string, k = 3): Promise<{ question: string, results: { text: string, score: number }[] }> {
    const qVec = await embed(question);
    return {
        question, results: PINECONE
            .map(chunk => ({ text: chunk.text, score: cosineSim(qVec, chunk.vector) }))
            .sort((x, y) => y.score - x.score)
            .slice(0, k)
    }
}

const results = await Promise.all([
    retrieve('customer wants their money back', 5),
    // retrieve('why is my tax amount slightly off after applying a discount'),
    // retrieve('how do I train a machine learning model'),
]);

console.dir(results, { depth: null, colors: true });
    