# Seismic for VS Code

Open a `.seismic` file for highlighting, bracket matching, comment toggling,
indentation and snippets. The extension follows the brace-delimited language
in `seismic/lang/src/program`. It runs without a compiler or language server.

```seismic
fn dot<dim N, A: Float>(x: &[N] A, y: &[N] A) -> f32 {
    contract for i in 0..N { (x[i], y[i]) }
}
```

Use `//` for a line comment or `/* ... */` for nested block comments. Angle
brackets stay unpaired so comparisons and shifts do not insert extra text.
Type a snippet prefix and select a completion. Tab moves through the fields.

- `fn`, `exact`, `par` and `for` start functions and loops.
- `reduce`, `reduce_by_index`, `contract` and `scan` build computations.
- `stream` handles lease outcomes and `collective` starts an all-reduce.
- `repr` declares packed planes. `native` binds an entry to a source asset.

## Local development

From this directory, open a development window with
`code --new-window --extensionDevelopmentPath="$PWD"`.

Run the tokenizer tests in a source checkout with Node 20 or later.

```sh
npm install --ignore-scripts --package-lock=false
npm test
```

The tests use VS Code's TextMate engine and Oniguruma. They check the lexer,
checker vocabulary, snippets, current kernels, library representations and
native fixtures. Highlighting does not establish that a program typechecks.

To install a local package, run

```sh
npx --yes @vscode/vsce package --no-dependencies --allow-missing-repository --skip-license
code --install-extension seismic-language-0.1.0.vsix
```
