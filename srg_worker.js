import { convertNumber, formatOutput } from "./srg_random.js?v=6";
import { sampleKorea } from "./korea_boundary.js?v=11";
self.onmessage = async ({ data }) => {
    try {
        const { runId, start, values } = data;
        const blocks = new Array(values.length);
        const buffer = new BigUint64Array(32);
        let supplements = 0;
        let offset = 32;
        for (let i = 0; i < values.length; i++) {
            const convert = convertNumber(values[i], sampleKorea);
            let step = await convert.next();
            while (!step.done) {
                if (offset === 32) {
                    crypto.getRandomValues(buffer);
                    offset = 0;
                }
                supplements++;
                step = await convert.next({ value: buffer[offset++] });
            }
            blocks[i] = formatOutput(step.value);
        }
        self.postMessage({ runId, start, blocks, supplements });
    } catch (error) {
        self.postMessage({ runId: data?.runId, error: error instanceof Error ? error.message : String(error) });
    }
};
