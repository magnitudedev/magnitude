import { describe, expect, it } from "vitest";
import * as FileSystem from "@effect/platform/FileSystem";
import { BunFileSystem } from "@effect/platform-bun";
import { Effect, Schema } from "effect";
import { lstat, mkdir, mkdtemp, readdir, readlink, symlink } from "node:fs/promises";
import { dirname, join } from "node:path";
import { tmpdir } from "node:os";
import {
  readStructuredFile,
  readRecoverableStructuredFile,
  writeStructuredFileAtomic,
  writeTextFileAtomic,
} from "./structured-file";

const run = <A, E>(effect: Effect.Effect<A, E, FileSystem.FileSystem>) =>
  Effect.runPromise(effect.pipe(Effect.provide(BunFileSystem.layer)));

const Value = Schema.Struct({ value: Schema.String });

describe("structured file", () => {
  it("distinguishes missing, invalid, and present", async () => {
    const dir = await mkdtemp(join(tmpdir(), "magnitude-structured-"));
    const path = join(dir, "value.json");

    expect((await run(readStructuredFile(path, Value)))._tag).toBe("Missing");

    await Bun.write(path, "{");
    expect((await run(readStructuredFile(path, Value)))._tag).toBe("Invalid");

    await Bun.write(path, JSON.stringify({ value: 42 }));
    expect((await run(readStructuredFile(path, Value)))._tag).toBe("Invalid");

    await run(writeStructuredFileAtomic(path, Value, { value: "complete" }));
    expect(await run(readStructuredFile(path, Value))).toEqual({
      _tag: "Present",
      value: { value: "complete" },
    });
  });

  it("leaves no temporary file after atomic publication", async () => {
    const dir = await mkdtemp(join(tmpdir(), "magnitude-structured-"));
    const path = join(dir, "value.json");

    await run(writeStructuredFileAtomic(path, Value, { value: "complete" }));

    expect(
      (await Array.fromAsync(new Bun.Glob("*.tmp").scan(dir))).length
    ).toBe(0);
  });

  it("recovers invalid leaves and escalates required failures without losing siblings", async () => {
    const dir = await mkdtemp(join(tmpdir(), "magnitude-structured-"));
    const path = join(dir, "value.json");
    const schema = Schema.Struct({
      keep: Schema.String,
      optional: Schema.optional(Schema.Number),
      nested: Schema.optional(Schema.Struct({ required: Schema.Number })),
    });
    await Bun.write(path, JSON.stringify({
      keep: "yes",
      optional: "bad",
      nested: { required: "bad" },
      future: { value: 1 },
    }));

    const result = await run(readRecoverableStructuredFile(path, schema, {
      rootDefault: () => ({ keep: "default" }),
    }));

    expect(result._tag).toBe("Present");
    if (result._tag !== "Present") return;
    expect(result.value).toEqual({ keep: "yes", future: { value: 1 } });
    expect(result.recovery.recovered).toBe(true);
    expect(result.recovery.resetRoot).toBe(false);
    expect(result.recovery.removedPaths).toContainEqual(["optional"]);
    expect(result.recovery.removedPaths).toContainEqual(["nested", "required"]);
    expect(result.recovery.removedPaths).toContainEqual(["nested"]);
  });

  it("applies a schema decoding default after removing an invalid property", async () => {
    const dir = await mkdtemp(join(tmpdir(), "magnitude-structured-"));
    const path = join(dir, "value.json");
    const schema = Schema.Struct({
      count: Schema.optionalWith(Schema.Number, { default: () => 10 }),
    });
    await Bun.write(path, JSON.stringify({ count: "bad" }));

    const result = await run(readRecoverableStructuredFile(path, schema, {
      rootDefault: () => ({ count: 10 }),
    }));

    expect(result._tag).toBe("Present");
    if (result._tag !== "Present") return;
    expect(result.value).toEqual({ count: 10 });
    expect(result.recovery.resetRoot).toBe(false);
  });

  it("removes invalid array entries without shifting later targets", async () => {
    const dir = await mkdtemp(join(tmpdir(), "magnitude-structured-"));
    const path = join(dir, "value.json");
    const schema = Schema.Struct({
      values: Schema.Array(Schema.Struct({ value: Schema.Number })),
    });
    await Bun.write(path, JSON.stringify({
      values: [{ value: "bad" }, { value: 2 }, { value: "also bad" }, { value: 4 }],
    }));

    const result = await run(readRecoverableStructuredFile(path, schema, {
      rootDefault: () => ({ values: [] }),
    }));

    expect(result._tag).toBe("Present");
    if (result._tag !== "Present") return;
    expect(result.value).toEqual({ values: [{ value: 2 }, { value: 4 }] });
  });

  it("distinguishes malformed JSON and resets an invalid root", async () => {
    const dir = await mkdtemp(join(tmpdir(), "magnitude-structured-"));
    const path = join(dir, "value.json");
    await Bun.write(path, "{");
    const malformed = await run(readRecoverableStructuredFile(path, Value, {
      rootDefault: () => ({ value: "default" }),
    }));
    expect(malformed._tag).toBe("Malformed");

    await Bun.write(path, JSON.stringify(42));
    const reset = await run(readRecoverableStructuredFile(path, Value, {
      rootDefault: () => ({ value: "default" }),
    }));
    expect(reset._tag).toBe("Present");
    if (reset._tag !== "Present") return;
    expect(reset.value).toEqual({ value: "default" });
    expect(reset.recovery.resetRoot).toBe(true);
  });

  it("preserves unknown fields through schema-aware encoding", async () => {
    const dir = await mkdtemp(join(tmpdir(), "magnitude-structured-"));
    const path = join(dir, "value.json");
    const value = { value: "complete", future: { enabled: true } };

    await run(writeStructuredFileAtomic(path, Value, value, {
      parseOptions: { onExcessProperty: "preserve" },
    }));

    expect(await Bun.file(path).json()).toEqual(value);
  });

  it("still rejects invalid application values while encoding", async () => {
    const dir = await mkdtemp(join(tmpdir(), "magnitude-structured-"));
    const path = join(dir, "value.json");

    const result = await run(Effect.either(
      writeStructuredFileAtomic(path, Value, { value: 42 } as never)
    ));

    expect(result._tag).toBe("Left");
    if (result._tag === "Left") expect(result.left._tag).toBe("StructuredFileEncodeFailed");
    expect(await Bun.file(path).exists()).toBe(false);
  });

  it("preserves a dangling relative symlink and creates missing target parent directories", async () => {
    const dir = await mkdtemp(join(tmpdir(), "magnitude-structured-"));
    const linkPath = join(dir, "config.json");
    const targetPath = join(dir, "dotfiles", "config.json");
    await symlink("./dotfiles/config.json", linkPath);

    const payload = JSON.stringify({ theme: "dark" }) + "\n";
    await run(writeTextFileAtomic(linkPath, payload));

    expect((await lstat(linkPath)).isSymbolicLink()).toBe(true);
    expect(await readlink(linkPath)).toBe("./dotfiles/config.json");
    expect(await Bun.file(targetPath).text()).toBe(payload);
    expect(await Bun.file(linkPath).text()).toBe(payload);
    expect(await readdir(dirname(targetPath))).toEqual(["config.json"]);
  });

  it("preserves a dangling relative symlink when the target parent directory already exists", async () => {
    const dir = await mkdtemp(join(tmpdir(), "magnitude-structured-"));
    const dotfilesDir = join(dir, "dotfiles");
    await mkdir(dotfilesDir, { recursive: true });
    const linkPath = join(dir, "config.json");
    const targetPath = join(dotfilesDir, "config.json");
    await symlink("./dotfiles/config.json", linkPath);

    const payload = JSON.stringify({ theme: "light" }) + "\n";
    await run(writeTextFileAtomic(linkPath, payload));

    expect((await lstat(linkPath)).isSymbolicLink()).toBe(true);
    expect(await readlink(linkPath)).toBe("./dotfiles/config.json");
    expect(await Bun.file(targetPath).text()).toBe(payload);
    expect(await Bun.file(linkPath).text()).toBe(payload);
  });

  it("preserves chained dangling symlinks and creates the final target", async () => {
    const dir = await mkdtemp(join(tmpdir(), "magnitude-structured-"));
    const link1 = join(dir, "link1.json");
    const link2 = join(dir, "links", "link2.json");
    const target = join(dir, "dotfiles", "missing-target.json");
    await mkdir(dirname(link2), { recursive: true });
    await symlink("./links/link2.json", link1);
    await symlink("../dotfiles/missing-target.json", link2);

    const payload = JSON.stringify({ chained: true }) + "\n";
    await run(writeTextFileAtomic(link1, payload));

    expect((await lstat(link1)).isSymbolicLink()).toBe(true);
    expect((await lstat(link2)).isSymbolicLink()).toBe(true);
    expect(await readlink(link1)).toBe("./links/link2.json");
    expect(await readlink(link2)).toBe("../dotfiles/missing-target.json");
    expect(await Bun.file(target).text()).toBe(payload);
    expect(await Bun.file(link1).text()).toBe(payload);
  });

  it("writes through an existing symlink and creates regular non-existent files", async () => {
    const dir = await mkdtemp(join(tmpdir(), "magnitude-structured-"));
    const existingTarget = join(dir, "dotfiles", "existing.json");
    const existingLink = join(dir, "existing-link.json");
    await Bun.write(existingTarget, JSON.stringify({ v: 1 }) + "\n");
    await symlink(existingTarget, existingLink);

    const updated = JSON.stringify({ v: 2 }) + "\n";
    await run(writeTextFileAtomic(existingLink, updated));

    expect((await lstat(existingLink)).isSymbolicLink()).toBe(true);
    expect(await readlink(existingLink)).toBe(existingTarget);
    expect(await Bun.file(existingTarget).text()).toBe(updated);

    const regularMissing = join(dir, "nested", "new-file.json");
    const fresh = JSON.stringify({ fresh: true }) + "\n";
    await run(writeTextFileAtomic(regularMissing, fresh));

    expect((await lstat(regularMissing)).isFile()).toBe(true);
    expect((await lstat(regularMissing)).isSymbolicLink()).toBe(false);
    expect(await Bun.file(regularMissing).text()).toBe(fresh);
  });

  it("fails instead of overwriting a symlink loop", async () => {
    const dir = await mkdtemp(join(tmpdir(), "magnitude-structured-"));
    const loopA = join(dir, "loop-a.json");
    const loopB = join(dir, "loop-b.json");
    await symlink(loopB, loopA);
    await symlink(loopA, loopB);

    const result = await run(Effect.either(writeTextFileAtomic(loopA, "{}\n")));

    expect(result._tag).toBe("Left");
    expect((await lstat(loopA)).isSymbolicLink()).toBe(true);
    expect((await lstat(loopB)).isSymbolicLink()).toBe(true);
  });
});
