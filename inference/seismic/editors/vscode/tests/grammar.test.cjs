const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { before, test } = require("node:test");
const onig = require("vscode-oniguruma");
const tm = require("vscode-textmate");
const { contributes } = require("../package.json");

const seismic = path.resolve(__dirname, "../../..");
const read = name => fs.readFileSync(path.join(seismic, name), "utf8");
const config = require("../" + contributes.languages[0].configuration);
const snippets = require("../" + contributes.snippets[0].path);
let grammar;

before(async () => {
  await onig.loadWASM(fs.readFileSync(require.resolve("vscode-oniguruma/release/onig.wasm")));
  const entry = contributes.grammars[0];
  const registry = new tm.Registry({
    onigLib: Promise.resolve(onig),
    loadGrammar: async scope => {
      assert.equal(scope, entry.scopeName);
      return require("../" + entry.path);
    }
  });
  grammar = await registry.loadGrammar(entry.scopeName);
});

function tokenize(source, file = "sample") {
  let stack = tm.INITIAL;
  const tokens = [];
  for (const [i, line] of source.split(/\r?\n/).entries()) {
    const result = grammar.tokenizeLine(line, stack);
    stack = result.ruleStack;
    for (const { startIndex, endIndex, scopes } of result.tokens) {
      const word = line.slice(startIndex, endIndex).trim();
      if (!word) continue;
      const scope = scopes.at(-1);
      assert.notEqual(scope, "source.seismic", file + ":" + (i + 1) + " unscoped " + word);
      tokens.push([word, scope]);
    }
  }
  assert.equal(stack.depth, 1, file + " ends inside a comment or string");
  return tokens;
}

function expect(source, expected) {
  const map = new Map(tokenize(source));
  for (const [word, scope] of Object.entries(expected)) {
    assert.equal(map.get(word), scope + ".seismic", word);
  }
}

test("every lexer keyword and checker builtin has a specific scope", () => {
  const lexer = read("lang/src/program/lexer.rs");
  const keywords = Array.from(lexer.matchAll(/"(\w+)"\s*=>\s*TokenKind::Kw/g), m => m[1]);
  assert.ok(keywords.includes("reduce_by_index"));
  for (const keyword of keywords) {
    assert.match(tokenize(keyword)[0][1], /^(keyword\.|storage\.|constant\.)/, keyword);
  }
  const checker = read("lang/src/program/check.rs");
  const body = checker.match(/fn builtin_call_return_ty\([\s\S]*?\n}/)[0];
  const builtins = Array.from(body.matchAll(/"(\w+)"/g), m => m[1]);
  assert.ok(builtins.includes("fma"));
  for (const builtin of builtins) expect(builtin + "(x)", { [builtin]: "support.function.builtin" });
});

test("comments nest across lines and asset paths isolate punctuation", () => {
  expect("/* a\n/* b */ fn\n*/ fn kernel() {} // par", {
    kernel: "entity.name.function", "// par": "comment.line.double-slash"
  });
  assert.deepEqual(tokenize("/* outer /* nested */ fn */").map(t => t[1]).filter(s => !s.startsWith("comment.")), []);
  expect('native copy for vulkan from "foo//bar.comp" { launch pass { threadgroups(1, 1, 1); } }', {
    copy: "entity.name.function", vulkan: "support.constant.backend",
    "foo//bar.comp": "string.quoted.double", pass: "entity.name.function",
    threadgroups: "support.function.native"
  });
  expect('"bad\\path"', { "\\": "invalid.illegal.asset-path" });
});

test("views, literals, laws and operators retain distinct scopes", () => {
  expect("exact fn dot<dim N, T: Float>(x: witness &[N] T @Paged) -> Option<Index<N>> {", {
    exact: "storage.modifier", dot: "entity.name.function", N: "entity.name.type.parameter",
    Float: "support.type", witness: "storage.modifier", "&": "storage.modifier.reference",
    Paged: "entity.other.attribute-name", Option: "support.type", Index: "support.type"
  });
  expect("reduce(TopK<K>) for i in 0..N { if i != 0 && !b || c { x[i] } }", {
    TopK: "support.constant.law", "..": "keyword.operator", "!=": "keyword.operator",
    "&&": "keyword.operator", "!": "keyword.operator", "||": "keyword.operator"
  });
  for (const n of ["0xff_ffu32", "0X20i32", "1_024u64", "2bf16", "1.5e-3f32", "1.2_3f16"]) {
    expect(n, { [n]: "constant.numeric" });
  }
  expect("object.await(); Ready(r) => { r.retire(); } Chain::Left", {
    await: "support.function.method", Ready: "constant.language.variant",
    "=>": "keyword.operator", "::": "punctuation.accessor"
  });
  expect("exact collective reduce_scatter(max, src, dst, scope = system);", {
    reduce_scatter: "support.function.collective", system: "support.constant.scope"
  });
});

test("representation grammar and retired syntax", () => {
  expect("repr q4: Numeric { plane codes: u4 @elem; wire gguf(packet_bytes = 32, grid_planes = e8m0 @ 1x32); }", {
    q4: "entity.name.type", codes: "variable.other.member", u4: "storage.type",
    elem: "entity.other.attribute-name", e8m0: "storage.type", x: "keyword.operator"
  });
  for (const [word, scope] of tokenize("tensor lower parallel requires and or not void tf32")) {
    assert.equal(scope, "variable.other.seismic", word);
  }
});

test("editing rules and expanded snippets use the current syntax", () => {
  assert.equal(config.comments.lineComment, "//");
  assert.deepEqual(config.comments.blockComment, ["/*", "*/"]);
  const indent = new RegExp(config.indentationRules.increaseIndentPattern);
  assert.ok(indent.test("par for i in 0..N { // body"));
  assert.ok(!indent.test("  // if x {"));
  assert.ok(!indent.test("let x = if b { y } else { z };"));
  assert.ok(new RegExp(config.indentationRules.decreaseIndentPattern).test("    };"));
  for (const { prefix, body } of Object.values(snippets)) {
    const values = new Map([["0", ""]]);
    const expanded = [body].flat().join("\n")
      .replace(/\$\{(\d+):([^}]+)}/g, (_, id, value) => { values.set(id, value); return value; })
      .replace(/\$(\d+)/g, (_, id) => { assert.ok(values.has(id), prefix); return values.get(id); });
    const stack = [];
    for (const [word, scope] of tokenize(expanded, prefix)) {
      if (scope !== "punctuation.section.brackets.seismic") continue;
      const pair = config.brackets.find(([open]) => open === word);
      if (pair) stack.push(pair[1]);
      else assert.equal(stack.pop(), word, prefix);
    }
    assert.deepEqual(stack, [], prefix);
  }
});

test("tokenize current kernels, representations, examples and native fixtures", () => {
  for (const dir of ["../seismic-std/lib", "../engine/kernels/computations", "examples/native",
                     "frontends/python/examples", "native-tests/fixtures"]) {
    const files = fs.readdirSync(path.join(seismic, dir), { recursive: true })
      .filter(name => name.endsWith(".seismic"));
    assert.ok(files.length, dir);
    for (const name of files) {
      const file = path.join(dir, name);
      tokenize(read(file), file);
    }
  }
});

test("all scalar and packed types, plane scopes and layout options", () => {
  const ast = read("lang/src/program/ast.rs");
  const names = source => Array.from(source.matchAll(/"(\w+)"\s*=>\s*(?:Self|DType)::/g), m => m[1]);
  const members = owner => {
    const values = names(ast.split("impl " + owner + " {")[1].split("\n}")[0]);
    assert.ok(values.length, owner);
    return values;
  };
  const scalars = names(read("lang/src/types.rs"));
  assert.ok(scalars.includes("f32"));
  for (const word of [...scalars, ...members("PackedElemType")]) expect(word, { [word]: "storage.type" });
  for (const attr of [...members("PlaneScope"), "Slab", "Paged"]) {
    expect("@" + attr, { [attr]: "entity.other.attribute-name" });
  }
  for (const owner of ["GridSignsAst", "ReprLayoutKind", "ReprOperandKind"]) {
    for (const word of members(owner)) expect(word, { [word]: "support.constant.representation" });
  }
});
