import { describe, expect, it } from "vitest";
import { encodeFloat32ToOpusOggWasm } from "./opus-encoder";

describe("WASM Opus encoder", () => {
  it("produces a non-empty Ogg stream for mono 16 kHz audio", async () => {
    const sampleRate = 16_000;
    const samples = new Float32Array(sampleRate); // one second of silence

    const blob = await encodeFloat32ToOpusOggWasm(samples, sampleRate);

    expect(blob.type).toBe("audio/ogg");
    expect(blob.size).toBeGreaterThan(100);

    const bytes = new Uint8Array(await blob.arrayBuffer());
    expect(String.fromCharCode(...bytes.subarray(0, 4))).toBe("OggS");
  });
});
