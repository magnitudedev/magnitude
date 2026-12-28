import { describe, expect, test } from "vitest";
import { Effect, Option } from "effect";
import { resolveEnginePortFrom } from "./layer";

describe("resolveEnginePortFrom", () => {
  test("defaults to ephemeral port 0 when neither env nor config sets a port", async () => {
    const port = await Effect.runPromise(resolveEnginePortFrom(Option.none(), {}));
    expect(port).toBe(0);
  });

  test("uses inference.enginePort from config.json when set", async () => {
    const port = await Effect.runPromise(resolveEnginePortFrom(Option.some(10101), {}));
    expect(port).toBe(10101);
  });

  test("prefers valid MAGNITUDE_ENGINE_PORT over config.json", async () => {
    const port = await Effect.runPromise(
      resolveEnginePortFrom(Option.some(10101), { MAGNITUDE_ENGINE_PORT: " 10102 " }),
    );
    expect(port).toBe(10102);
  });

  test("ignores invalid MAGNITUDE_ENGINE_PORT values and falls back cleanly", async () => {
    for (const bad of ["0", "65536", "-1", "abc", "10101.5", "10101px"]) {
      const port = await Effect.runPromise(
        resolveEnginePortFrom(Option.some(10101), { MAGNITUDE_ENGINE_PORT: bad }),
      );
      expect(port).toBe(10101);
      const fallbackZero = await Effect.runPromise(
        resolveEnginePortFrom(Option.none(), { MAGNITUDE_ENGINE_PORT: bad }),
      );
      expect(fallbackZero).toBe(0);
    }
  });
});
