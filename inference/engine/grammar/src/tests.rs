use super::*;
use std::{collections::BTreeSet, sync::Arc};

/// Tokens 0..=255 spell their byte; 256 is the stop token.
struct ByteTable {
    bytes: Vec<Vec<u8>>,
    stops: BTreeSet<TokenId>,
}

impl ByteTable {
    fn new() -> Arc<Self> {
        let mut bytes = (0..=255u8).map(|byte| vec![byte]).collect::<Vec<_>>();
        bytes.push(b"<eos>".to_vec());
        Arc::new(Self {
            bytes,
            stops: BTreeSet::from([TokenId(256)]),
        })
    }
}

impl TokenTable for ByteTable {
    fn len(&self) -> usize {
        257
    }
    fn bytes(&self, token: TokenId) -> Option<&[u8]> {
        self.bytes.get(token.0 as usize).map(Vec::as_slice)
    }
    fn stop_tokens(&self) -> &BTreeSet<TokenId> {
        &self.stops
    }
    fn is_special(&self, token: TokenId) -> bool {
        self.stops.contains(&token)
    }
    fn encode(&self, text: &str) -> Result<Vec<TokenId>, String> {
        Ok(text.bytes().map(|byte| TokenId(byte.into())).collect())
    }
}

fn vocabulary() -> Vocabulary {
    Vocabulary::new(
        ByteTable::new(),
        264,
        CacheLimits {
            entries: 0,
            bytes: 0,
        },
    )
    .unwrap()
}

fn tokens(text: &str) -> Vec<TokenId> {
    text.bytes().map(|byte| TokenId(byte.into())).collect()
}

/// Whether the grammar accepts the complete text followed by the stop token.
fn accepts(vocabulary: &mut Vocabulary, grammar: &Grammar, text: &str) -> bool {
    let state = vocabulary.bind(grammar, &[]).unwrap();
    let mut input = tokens(text);
    input.push(TokenId(256));
    state.advance(&input).is_ok()
}

/// Masks along every prefix of `text`, until the grammar rejects it.
fn masks(vocabulary: &mut Vocabulary, grammar: &Grammar, text: &str) -> Vec<Vec<u32>> {
    let mut state = vocabulary.bind(grammar, &[]).unwrap();
    let mut masks = Vec::new();
    for token in tokens(text) {
        masks.push(Constraint::mask(&state).unwrap().to_vec());
        match state.advance(&[token]) {
            Ok(next) => state = next,
            Err(_) => return masks,
        }
    }
    masks.push(Constraint::mask(&state).unwrap().to_vec());
    masks
}

use magnitude_generation::Constraint;

/// The compiled grammar and the character-level oracle agree on every text
/// and every mask along it, and both match the expectation.
fn check_language(gbnf: &str, accepted: &[&str], rejected: &[&str]) -> CompileReport {
    let compiled = compile(gbnf).unwrap();
    let oracle = compile_characters(gbnf).unwrap();
    let mut vocabulary = vocabulary();
    for (texts, expected) in [(accepted, true), (rejected, false)] {
        for text in texts {
            assert_eq!(
                accepts(&mut vocabulary, &compiled.grammar, text),
                expected,
                "compiled {text:?}\n{}",
                compiled.grammar.lark()
            );
            assert_eq!(
                accepts(&mut vocabulary, &oracle, text),
                expected,
                "oracle {text:?}"
            );
            assert_eq!(
                masks(&mut vocabulary, &compiled.grammar, text),
                masks(&mut vocabulary, &oracle, text),
                "masks along {text:?}\n{}",
                compiled.grammar.lark()
            );
        }
    }
    compiled.report
}

/// Reasoning closed by a delimiter, then recursive JSON-like values.
const REASONING_JSON: &str = r#"root ::= "<t>" reasoning space value
reasoning ::= [^<] reasoning | "<" open
open ::= "/" slash | "<" open | [^/<] reasoning
slash ::= "t" tee | "<" open | [^t<] reasoning
tee ::= ">" | "<" open | [^><] reasoning
value ::= object | array | string | "null"
object ::= "{" space (string ":" space value ("," space string ":" space value)*)? space "}"
array ::= "[" space (value ("," space value)*)? space "]"
string ::= "\"" [^"]* "\""
space ::= | " " | "\n"
"#;

/// Free text the first byte of the following recursion can continue:
/// greedy lexing would lose "abx".
const OVERRUN: &str = r#"root ::= [a-z]* nest
nest ::= "(" nest ")" | "x"
"#;

/// Two parses stay alive through the recursion, so after it "b" and "bce"
/// are allowed together.
const AMBIGUOUS_CONTEXTS: &str = r#"root ::= "a" nest "b" tail | "a" nest "bce"
nest ::= "(" nest ")" | "k"
tail ::= "cd" | "[" tail "]"
"#;

#[test]
fn rejects_inadmissible_sources() {
    for invalid in [
        "root ::= missing",
        "root ::= \"\\uD800\"",
        "root ::= [z-a]",
        "root ::= \"x\"{3,2}",
        "root ::= (\"x\"",
        "root ::= \"x\"\nroot ::= \"y\"",
        "other ::= \"x\"",
    ] {
        assert!(
            matches!(compile(invalid), Err(GrammarError::Syntax(_))),
            "{invalid}"
        );
    }
    assert!(matches!(
        compile("root ::= loop\nloop ::= \"a\" loop"),
        Err(GrammarError::Language(_))
    ));
}

#[test]
fn preserves_unicode_classes_repetitions_and_names() {
    let cases: [(&str, &[&str], &[&str]); 5] = [
        (
            "root ::= start A a\nstart ::= \"\\u000a\"\nA ::= [\\x61-\\u0062]{1,2}\na ::= \"\\U0001f999\"\n",
            &["\na🦙", "\nbb🦙"],
            &["na🦙", "\nccc🦙", "\na"],
        ),
        (
            "root ::= (\"a\" |\n \"b\")+ [^x-z]? # comment\n",
            &["a", "abba!", "b\n"],
            &["", "abz", "xx"],
        ),
        ("root ::= .{2,3}\n", &["é🦙", "\n\n", "abc"], &["a", "abcd"]),
        ("root ::= \"a\"{2,}\n", &["aa", "aaaa"], &["", "a", "aab"]),
        (
            "root ::= x | dead\nx ::= \"x\"\ndead ::= \"d\" dead\n",
            &["x"],
            &["d", "dd"],
        ),
    ];
    for (gbnf, accepted, rejected) in cases {
        let report = check_language(gbnf, accepted, rejected);
        assert_eq!(report.character_lexemes, 0, "{gbnf}");
    }
}

#[test]
fn reasoning_scanner_and_recursive_values_are_word_level() {
    let report = check_language(
        REASONING_JSON,
        &[
            "<t>a<b</t>{\"k\": [null, {\"x\":\"y\"}]}",
            "<t></t> [ ]",
            "<t>x</t>\n{ }",
            "<t>{\"not\": \"json yet\"}</t>\"s\"",
            "<t><</t>{\"a\":{\"b\":{\"c\":[[[]]]}}}",
        ],
        &[
            "<t>a</t>{\"k\" null}",
            "<t>a</t>[",
            "<t>a{}",
            "<t>a</t>  {}",
            "<t>a</t>{} ",
        ],
    );
    assert_eq!(report.scanners, 1);
    assert_eq!(report.character_lexemes, 0);
    // The reasoning scanner, its delimiter and the separating space are one
    // lexeme.
    let lark = compile(REASONING_JSON).unwrap().grammar;
    assert!(lark.lark().contains("\"<t>\""), "{}", lark.lark());
}

#[test]
fn lexically_ambiguous_grammars_are_character_level_only_where_needed() {
    let report = check_language(
        OVERRUN,
        &["abx", "x", "ab((x))", "(x)"],
        &["ab(x", "abx)", "ab", "ABx"],
    );
    assert!(report.character_lexemes > 0);
    let report = check_language(
        AMBIGUOUS_CONTEXTS,
        &["akbcd", "akbce", "a((k))b[[cd]]", "a(k)bce"],
        &["akbc", "akb", "akbcde", "a(k))bcd"],
    );
    assert!(report.character_lexemes > 0);
}

#[test]
fn recursive_scanners_and_nested_structure() {
    check_language(
        "root ::= scanner object\nscanner ::= [^<] scanner | \"<\"\nobject ::= \"(\" object \" )\" | \"value\"\n",
        &["arbitrary scanner prefix <((value ) )", "<value"],
        &["prefix <(value", "prefix"],
    );
    check_language(
        "root ::= scan \"b\"\nscan ::= \"a\" scan | \"b\" scan | \"\"\n",
        &["b", "ab", "bb", "aabb"],
        &["", "a", "ba"],
    );
}

/// Text up to a delimiter, then any number of calls each opened by that
/// delimiter and holding recursion: the tool-call section of a whole-completion
/// grammar whose arguments are free-form objects.
const SCANNED_CALLS: &str = r#"root ::= text ("<c>" nest ">")*
text ::= | "<" open | [^<] text
open ::= | "<" open | "c" tag | [^<c] text
tag ::= | "<" open | [^<>] text
nest ::= "(" nest ")" | "x"
"#;

#[test]
fn a_scanner_and_its_delimiter_share_a_lexeme_across_a_call_loop() {
    // The scanner continues over the delimiter's first byte, so it is exact
    // under greedy lexing only in one lexeme with the delimiter: the loop is
    // peeled rather than its head left between them, which would render the
    // free text one character at a time.
    let report = check_language(
        SCANNED_CALLS,
        &[
            "",
            "free <text> <c",
            "a<c>(x)><c>((x))>",
            "<<c<c x<c>x>",
            "<c>x>",
        ],
        &["a<c>", "a<c>(x)> b", "<c>(x)", "a<c>(x)>><c", "<c>>"],
    );
    assert_eq!(report.peeled, 1, "{report:?}");
    assert_eq!(report.character_lexemes, 0, "{report:?}");
}

/// llama.cpp's any-order argument lattice: one rule per subset of the
/// remaining required arguments.
fn lattice(arguments: usize, recursive: bool) -> String {
    // Reasoning is any text up to and including the first "</t>".
    let mut gbnf = String::from("root ::= \"<t>\" reasoning \"\\n\" call\n");
    gbnf.push_str("reasoning ::= [^<] reasoning | \"<\" open\n");
    gbnf.push_str("open ::= \"/\" slash | \"<\" open | [^/<] reasoning\n");
    gbnf.push_str("slash ::= \"t\" tee | \"<\" open | [^t<] reasoning\n");
    gbnf.push_str("tee ::= \">\" | \"<\" open | [^><] reasoning\n");
    gbnf.push_str("call ::= \"<function=f>\\n\" args-full \"</function>\"\n");
    gbnf.push_str("value ::= [^\\n]+\n");
    if recursive {
        gbnf.push_str("json ::= \"{\" (json (\",\" json)*)? \"}\" | \"1\"\n");
    }
    for index in 0..arguments {
        let value = if recursive && index == 0 {
            "json"
        } else {
            "value"
        };
        gbnf.push_str(&format!(
            "arg{index} ::= \"<parameter=p{index}>\\n\" {value} \"\\n</parameter>\\n\"\n"
        ));
    }
    let full = (1u32 << arguments) - 1;
    for subset in 1..=full {
        let name = if subset == full {
            "args-full".to_string()
        } else {
            format!("args-{subset}")
        };
        let alternatives = (0..arguments)
            .filter(|index| subset & (1 << index) != 0)
            .map(|index| {
                let rest = subset & !(1 << index);
                if rest == 0 {
                    format!("arg{index}")
                } else if rest == full {
                    format!("arg{index} args-full")
                } else {
                    format!("arg{index} args-{rest}")
                }
            })
            .collect::<Vec<_>>();
        gbnf.push_str(&format!("{name} ::= {}\n", alternatives.join(" | ")));
    }
    gbnf
}

#[test]
fn regular_argument_lattices_compile_to_one_lexeme_of_linear_size() {
    let mut previous = 0;
    for arguments in 1..=6 {
        let gbnf = lattice(arguments, false);
        let report = compile(&gbnf).unwrap().report;
        assert_eq!(report.earley_rules, 1, "{arguments}");
        assert_eq!(report.lexemes, 1, "{arguments}");
        assert_eq!(report.character_lexemes, 0);
        assert!(report.lark_bytes <= 8 * report.gbnf_bytes, "{report:?}");
        assert!(report.lark_bytes > previous);
        previous = report.lark_bytes;
    }
    check_language(
        &lattice(3, false),
        &[
            "<t>a<b</t>\n<function=f>\n<parameter=p1>\nx\n</parameter>\n<parameter=p0>\ny\n</parameter>\n<parameter=p2>\nz\n</parameter>\n</function>",
        ],
        &[
            "<t></t>\n<function=f>\n<parameter=p1>\nx\n</parameter>\n<parameter=p1>\ny\n</parameter>\n<parameter=p2>\nz\n</parameter>\n</function>",
            "<t></t>\n<function=f>\n<parameter=p1>\nx\n</parameter>\n</function>",
        ],
    );
}

#[test]
fn recursive_argument_lattices_stay_word_level_and_bounded() {
    for arguments in 1..=6 {
        let gbnf = lattice(arguments, true);
        let report = compile(&gbnf).unwrap().report;
        assert_eq!(report.character_lexemes, 0, "{arguments}: {report:?}");
        assert_eq!(report.exhausted_questions, 0, "{arguments}: {report:?}");
        assert!(
            report.lark_bytes <= ALLOWANCE_BOUND * report.gbnf_bytes,
            "{report:?}"
        );
    }
    check_language(
        &lattice(3, true),
        &[
            "<t>r</t>\n<function=f>\n<parameter=p1>\nx\n</parameter>\n<parameter=p0>\n{{1},1}\n</parameter>\n<parameter=p2>\nz\n</parameter>\n</function>",
            "<t></t>\n<function=f>\n<parameter=p0>\n1\n</parameter>\n<parameter=p2>\nz\n</parameter>\n<parameter=p1>\nx\n</parameter>\n</function>",
        ],
        &[
            "<t></t>\n<function=f>\n<parameter=p0>\n{1\n</parameter>\n<parameter=p2>\nz\n</parameter>\n<parameter=p1>\nx\n</parameter>\n</function>",
            "<t></t>\n<function=f>\n<parameter=p0>\n1\n</parameter>\n</function>",
        ],
    );
}

const ALLOWANCE_BOUND: usize = 2 * terminal::ALLOWANCE_FACTOR;

#[test]
fn compiled_grammars_are_cached_by_source() {
    let cache = CompileCache::new(1, 1 << 20);
    let first = cache.compile("root ::= \"a\"").unwrap();
    assert!(Arc::ptr_eq(
        &first,
        &cache.compile("root ::= \"a\"").unwrap()
    ));
    let other = cache.compile("root ::= \"b\"").unwrap();
    assert!(!Arc::ptr_eq(
        &first,
        &cache.compile("root ::= \"a\"").unwrap()
    ));
    assert!(!Arc::ptr_eq(
        &other,
        &cache.compile("root ::= \"a\"").unwrap()
    ));
    assert!(matches!(
        cache.compile("root ::= missing"),
        Err(GrammarError::Syntax(_))
    ));
}

#[test]
fn binding_consumes_the_prefix_and_caches_by_grammar() {
    let mut vocabulary = Vocabulary::new(
        ByteTable::new(),
        264,
        CacheLimits {
            entries: 2,
            bytes: 1 << 20,
        },
    )
    .unwrap();
    let grammar = compile("root ::= \"prefix:ab\"").unwrap().grammar;
    let initial = vocabulary.bind(&grammar, &tokens("prefix:")).unwrap();
    assert_eq!(initial.position(), 0);
    assert_eq!(initial.forced(1).unwrap(), tokens("a"));
    let advanced = initial.advance(&tokens("a")).unwrap();
    assert_eq!(advanced.forced(5).unwrap(), tokens("b"));
    vocabulary.bind(&grammar, &tokens("prefix:")).unwrap();
    assert_eq!(vocabulary.cache_hits(), 1);
    assert!(vocabulary.bind(&grammar, &tokens("wrong")).is_err());
    assert!(vocabulary.bind(&grammar, &[TokenId(256)]).is_err());
}

/// Deterministic pseudo-random strings of a grammar and near misses: the
/// compiled grammar and the oracle must agree on all of them.
#[test]
fn compiled_grammars_agree_with_the_oracle_on_generated_texts() {
    struct Random(u64);
    impl Random {
        fn below(&mut self, bound: usize) -> usize {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 33) as usize) % bound.max(1)
        }
    }
    /// Whether a complete derivation was written within the depth bound.
    fn generate(
        rules: &gbnf::Rules,
        expr: &gbnf::Expr,
        random: &mut Random,
        depth: usize,
        out: &mut String,
    ) -> bool {
        if depth > 60 {
            return false;
        }
        match expr {
            gbnf::Expr::Literal(text) => {
                out.push_str(text);
                true
            }
            gbnf::Expr::Class { negated, ranges } => {
                let candidates = [
                    'a', 'b', 'k', 'x', '<', '/', 't', '>', '"', '{', '}', '(', ')', '[', ']', ' ',
                    '\n', '1', ',', 'c', 'd', 'e',
                ];
                let fits = |c: char| ranges.iter().any(|(s, e)| (*s..=*e).contains(&c)) != *negated;
                let options = candidates
                    .iter()
                    .copied()
                    .filter(|&c| fits(c))
                    .collect::<Vec<_>>();
                match options.get(random.below(options.len())) {
                    Some(&c) => out.push(c),
                    None if !*negated => out.push(ranges[0].0),
                    None => return false,
                }
                true
            }
            gbnf::Expr::Any => {
                out.push('a');
                true
            }
            gbnf::Expr::Reference(name) => generate(rules, &rules[name], random, depth + 1, out),
            gbnf::Expr::Sequence(parts) => parts
                .iter()
                .all(|part| generate(rules, part, random, depth, out)),
            gbnf::Expr::Alternative(parts) => {
                // Deep in a derivation, prefer alternatives that end it.
                let closing = parts
                    .iter()
                    .filter(|part| {
                        let mut names = BTreeSet::new();
                        part.references(&mut names);
                        names.is_empty()
                    })
                    .collect::<Vec<_>>();
                let part = if depth > 8 && !closing.is_empty() {
                    closing[random.below(closing.len())]
                } else {
                    &parts[random.below(parts.len())]
                };
                generate(rules, part, random, depth, out)
            }
            gbnf::Expr::Repeat(part, min, max) => {
                let limit = max.unwrap_or(min + 3).min(min + 3);
                let count = if depth > 8 {
                    *min as usize
                } else {
                    *min as usize + random.below((limit - min + 1) as usize)
                };
                (0..count).all(|_| generate(rules, part, random, depth + 1, out))
            }
        }
    }
    let mut vocabulary = vocabulary();
    let mut random = Random(7);
    for gbnf in [
        REASONING_JSON,
        OVERRUN,
        AMBIGUOUS_CONTEXTS,
        &lattice(3, true),
    ] {
        let rules = gbnf::parse(gbnf).unwrap();
        let compiled = compile(gbnf).unwrap().grammar;
        let oracle = compile_characters(gbnf).unwrap();
        let mut generated = 0;
        while generated < 40 {
            let mut text = String::new();
            if !generate(&rules, &rules["root"], &mut random, 0, &mut text) {
                continue;
            }
            generated += 1;
            assert!(accepts(&mut vocabulary, &oracle, &text), "{gbnf}\n{text:?}");
            let mut variants = vec![text.clone()];
            if !text.is_empty() {
                let at = text
                    .char_indices()
                    .map(|(index, _)| index)
                    .nth(random.below(text.chars().count()))
                    .unwrap();
                let mut removed = text.clone();
                removed.remove(at);
                variants.push(removed);
                let mut inserted = text.clone();
                inserted.insert(at, ['<', '"', '}', 'x', '\n'][random.below(5)]);
                variants.push(inserted);
            }
            for variant in variants {
                assert_eq!(
                    accepts(&mut vocabulary, &compiled, &variant),
                    accepts(&mut vocabulary, &oracle, &variant),
                    "{gbnf}\n{variant:?}\n{}",
                    compiled.lark()
                );
            }
        }
    }
}

#[test]
fn vocabulary_rejects_out_of_range_stop_tokens() {
    struct OutOfRangeStops {
        bytes: Vec<Vec<u8>>,
        stops: BTreeSet<TokenId>,
    }
    impl TokenTable for OutOfRangeStops {
        fn len(&self) -> usize {
            self.bytes.len()
        }
        fn bytes(&self, token: TokenId) -> Option<&[u8]> {
            self.bytes.get(token.0 as usize).map(Vec::as_slice)
        }
        fn stop_tokens(&self) -> &BTreeSet<TokenId> {
            &self.stops
        }
        fn is_special(&self, token: TokenId) -> bool {
            self.stops.contains(&token)
        }
        fn encode(&self, text: &str) -> Result<Vec<TokenId>, String> {
            Ok(text.bytes().map(|byte| TokenId(byte.into())).collect())
        }
    }
    let bytes = (0..=255u8).map(|byte| vec![byte]).collect::<Vec<_>>();
    // Stop token equals table.len() (within projection 264, but outside table).
    let table = Arc::new(OutOfRangeStops {
        bytes,
        stops: BTreeSet::from([TokenId(256)]),
    });
    let err = Vocabulary::new(
        table,
        264,
        CacheLimits {
            entries: 0,
            bytes: 0,
        },
    )
    .err()
    .expect("out-of-range stop token must be rejected");
    assert!(matches!(err, GrammarError::Binding(_)), "{err:?}");
}

#[test]
#[allow(clippy::disallowed_methods)]
fn compile_cache_deduplicates_concurrent_misses() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let cache = Arc::new(CompileCache::new(8, 1024 * 1024));
    let gbnf = r#"root ::= "hello" | "world""#;
    let invocations = Arc::new(AtomicUsize::new(0));
    let leader_entered = Arc::new(std::sync::Barrier::new(2));
    let release_leader = Arc::new(std::sync::Barrier::new(2));

    let results: Vec<Arc<Compiled>> = std::thread::scope(|scope| {
        let cache1 = cache.clone();
        let inv1 = invocations.clone();
        let entered = leader_entered.clone();
        let release = release_leader.clone();
        let h1 = scope.spawn(move || {
            cache1
                .compile_with(gbnf, |src| {
                    inv1.fetch_add(1, Ordering::SeqCst);
                    entered.wait();
                    release.wait();
                    compile(src)
                })
                .unwrap()
        });

        // Wait until the leader is inside the compiler so waiters definitely
        // hit the single-flight path rather than racing on the initial lock.
        leader_entered.wait();

        let waiters = (0..3)
            .map(|_| {
                let cache = cache.clone();
                let inv = invocations.clone();
                scope.spawn(move || {
                    cache
                        .compile_with(gbnf, |src| {
                            inv.fetch_add(1, Ordering::SeqCst);
                            compile(src)
                        })
                        .unwrap()
                })
            })
            .collect::<Vec<_>>();

        // Wait deterministically until all 3 waiters have attached to the
        // in-flight compilation before releasing the leader.
        while cache.in_flight_waiters(gbnf) < 3 {
            std::thread::yield_now();
        }
        release_leader.wait();

        let mut out = vec![h1.join().unwrap()];
        for h in waiters {
            out.push(h.join().unwrap());
        }
        out
    });

    assert_eq!(
        invocations.load(Ordering::SeqCst),
        1,
        "single-flight cache must compile a concurrent miss exactly once"
    );
    for compiled in &results[1..] {
        assert!(
            Arc::ptr_eq(&results[0], compiled),
            "concurrent misses must converge on one cached Arc<Compiled>"
        );
    }
}

#[test]
#[allow(clippy::disallowed_methods)]
fn compile_cache_single_flight_handles_errors_and_leader_panic() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let cache = Arc::new(CompileCache::new(8, 1024 * 1024));

    // 1. Compilation error is shared with waiters without running twice or deadlocking.
    let err_gbnf = "root ::= missing";
    let err_calls = Arc::new(AtomicUsize::new(0));
    let entered = Arc::new(std::sync::Barrier::new(2));
    let release = Arc::new(std::sync::Barrier::new(2));
    std::thread::scope(|scope| {
        let c1 = cache.clone();
        let calls1 = err_calls.clone();
        let e1 = entered.clone();
        let r1 = release.clone();
        let h1 = scope.spawn(move || {
            c1.compile_with(err_gbnf, |src| {
                calls1.fetch_add(1, Ordering::SeqCst);
                e1.wait();
                r1.wait();
                compile(src)
            })
        });
        entered.wait();
        let c2 = cache.clone();
        let calls2 = err_calls.clone();
        let h2 = scope.spawn(move || {
            c2.compile_with(err_gbnf, |src| {
                calls2.fetch_add(1, Ordering::SeqCst);
                compile(src)
            })
        });
        while cache.in_flight_waiters(err_gbnf) < 1 {
            std::thread::yield_now();
        }
        release.wait();
        assert!(matches!(h1.join().unwrap(), Err(GrammarError::Syntax(_))));
        assert!(matches!(h2.join().unwrap(), Err(GrammarError::Syntax(_))));
    });
    assert_eq!(err_calls.load(Ordering::SeqCst), 1);

    // 2. If the leader panics mid-compile, waiters unblock, retry, and succeed.
    let panic_gbnf = r#"root ::= "recovered""#;
    let panic_calls = Arc::new(AtomicUsize::new(0));
    let entered = Arc::new(std::sync::Barrier::new(2));
    let release = Arc::new(std::sync::Barrier::new(2));
    let recovered = std::thread::scope(|scope| {
        let c1 = cache.clone();
        let calls1 = panic_calls.clone();
        let e1 = entered.clone();
        let r1 = release.clone();
        let h1 = scope.spawn(move || {
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = c1.compile_with(panic_gbnf, |_| {
                    calls1.fetch_add(1, Ordering::SeqCst);
                    e1.wait();
                    r1.wait();
                    panic!("simulated compiler panic");
                });
            }));
        });
        entered.wait();
        let c2 = cache.clone();
        let calls2 = panic_calls.clone();
        let h2 = scope.spawn(move || {
            c2.compile_with(panic_gbnf, |src| {
                calls2.fetch_add(1, Ordering::SeqCst);
                compile(src)
            })
            .unwrap()
        });
        while cache.in_flight_waiters(panic_gbnf) < 1 {
            std::thread::yield_now();
        }
        release.wait();
        h1.join().unwrap();
        h2.join().unwrap()
    });
    assert_eq!(panic_calls.load(Ordering::SeqCst), 2);
    // Subsequent lookup hits the cache populated by the recovered waiter.
    let cached = cache.compile(panic_gbnf).unwrap();
    assert!(Arc::ptr_eq(&recovered, &cached));
}

#[test]
fn constraint_advance_handles_terminal_stop_token_acceptance() {
    let mut vocab = vocabulary();
    let compiled = compile(r#"root ::= "ab" "c"?"#).unwrap();
    let state = vocab.bind(&compiled.grammar, &[]).unwrap();

    // Not accepting before "ab" is complete: stop token must be rejected.
    let after_a = state.advance(&tokens("a")).unwrap();
    assert!(!after_a.stopped());
    assert!(matches!(
        after_a.advance(&[TokenId(256)]),
        Err(GrammarError::Violation(_))
    ));

    // Accepting after "ab" (non-stopped parser, optional "c" still possible): stop succeeds.
    let after_ab = after_a.advance(&tokens("b")).unwrap();
    assert!(after_ab.accepting().unwrap());
    let stopped_ab = after_ab.advance(&[TokenId(256)]).unwrap();
    assert!(stopped_ab.stopped());
    assert!(matches!(
        stopped_ab.advance(&tokens("c")),
        Err(GrammarError::Violation(_))
    ));

    // Finite completion after "abc" (parser already stopped after last content token): stop succeeds.
    let stopped_abc = after_ab
        .advance(&[TokenId(b'c' as u32), TokenId(256)])
        .unwrap();
    assert!(stopped_abc.stopped());
}

/// Multi-token vocabulary exercising BPE-like words, whitespace, newlines,
/// JSON punctuation, `<...>` tags, and `[TOOL_CALLS]` alongside all 256 bytes.
struct MultiTokenTable {
    bytes: Vec<Vec<u8>>,
    stops: BTreeSet<TokenId>,
    unusable: BTreeSet<u32>,
    special: BTreeSet<TokenId>,
}

impl MultiTokenTable {
    fn new(include_unusable: bool) -> Arc<Self> {
        let mut bytes: Vec<Vec<u8>> = (0..=255u8).map(|b| vec![b]).collect();
        let extras: &[&[u8]] = &[
            b"hello",
            b" world",
            b"the ",
            b"function",
            b".\n",
            b"\n\n",
            b"    ",
            b"\"key\"",
            b"\\n",
            b"<t>",
            b"</t>",
            b"<think>",
            b"</think>",
            b"<tool_call>",
            b"</tool_call>",
            b"<c>",
            b"[TOOL_CALLS]",
            b"[abc]",
            b"foo<bar",
            b"bar[baz",
            b"a\"b\\c",
            b"12345",
            b"<tool",
            b"\n<",
            b"}<",
        ];
        for extra in extras {
            bytes.push(extra.to_vec());
        }
        let special = (256..bytes.len())
            .filter(|&id| bytes[id].starts_with(b"<") && bytes[id].ends_with(b">"))
            .map(|id| TokenId(id as u32))
            .collect();
        // Add synthetic BPE-like word tokens to exercise trie slicing.
        for i in 0..2000u32 {
            bytes.push(format!(" w{i}").into_bytes());
        }
        let mut unusable = BTreeSet::new();
        if include_unusable {
            unusable.insert(bytes.len() as u32);
            bytes.push(b"<unused>".to_vec());
        }
        let stop_id = TokenId(bytes.len() as u32);
        bytes.push(b"<eos>".to_vec());
        Arc::new(Self {
            bytes,
            stops: BTreeSet::from([stop_id]),
            unusable,
            special,
        })
    }

    fn stop_token(&self) -> TokenId {
        *self.stops.iter().next().unwrap()
    }

    fn token(&self, text: &str) -> TokenId {
        let id = self.bytes.iter().position(|bytes| bytes == text.as_bytes());
        TokenId(id.unwrap() as u32)
    }
}

impl TokenTable for MultiTokenTable {
    fn len(&self) -> usize {
        self.bytes.len()
    }
    fn bytes(&self, token: TokenId) -> Option<&[u8]> {
        if self.unusable.contains(&token.0) {
            return None;
        }
        self.bytes.get(token.0 as usize).map(Vec::as_slice)
    }
    fn stop_tokens(&self) -> &BTreeSet<TokenId> {
        &self.stops
    }
    fn is_special(&self, token: TokenId) -> bool {
        self.special.contains(&token)
    }
    fn encode(&self, text: &str) -> Result<Vec<TokenId>, String> {
        let mut tokens = Vec::new();
        let mut rest = text.as_bytes();
        while let Some(&byte) = rest.first() {
            let token = self
                .special
                .iter()
                .copied()
                .find(|token| rest.starts_with(&self.bytes[token.0 as usize]))
                .unwrap_or(TokenId(byte.into()));
            rest = &rest[self.bytes[token.0 as usize].len()..];
            tokens.push(token);
        }
        Ok(tokens)
    }
}

#[test]
fn a_required_marker_is_written_by_its_own_token() {
    let table = MultiTokenTable::new(false);
    let limits = CacheLimits {
        entries: 0,
        bytes: 0,
    };
    let mut vocabulary = Vocabulary::new(table.clone(), table.len(), limits).unwrap();
    for (gbnf, before, admitted, removed) in [
        (
            r#"root ::= ("<think>" [a-z]* "</think>")? "\n"? "<tool_call>" [a-z}]+ "</tool_call>""#,
            "",
            vec!["<think>", "<tool_call>", "\n"],
            vec!["<", "<tool", "\n<"],
        ),
        (
            r#"root ::= "<tool_call>" [a-z}]+ "</tool_call>""#,
            "<tool_call>a",
            vec!["</tool_call>", "}", "hello"],
            vec!["<", "}<"],
        ),
        (
            r#"root ::= [a-z]+ ("<tool_call>" | "<b>")"#,
            "a",
            vec!["<tool_call>", "<", "hello"],
            vec![],
        ),
        (
            r#"root ::= text "<tool_call>"
text ::= | [^<] text | "<" [^t] text"#,
            "a",
            vec!["<tool_call>", "<", "\n<", "}<"],
            vec![],
        ),
        (
            r#"root ::= [a-z]+ ("<" | "<tool_call>")"#,
            "a",
            vec!["<tool_call>", "<"],
            vec![],
        ),
    ] {
        let grammar = compile(gbnf).unwrap().grammar;
        let mut state = vocabulary.bind(&grammar, &[]).unwrap();
        if !before.is_empty() {
            state = state.advance(&table.encode(before).unwrap()).unwrap();
        }
        let mask = Constraint::mask(&state).unwrap();
        for text in admitted {
            assert!(
                vocabulary::allowed(&mask, table.token(text)),
                "{gbnf}: {text:?} left out"
            );
        }
        for text in removed {
            assert!(
                !vocabulary::allowed(&mask, table.token(text)),
                "{gbnf}: {text:?} admitted"
            );
        }
    }
}

/// Reference preview matching the pre-optimization `fork` + `stage` loop.
fn reference_preview_masks(
    constraint: &GrammarConstraint,
    proposal: &[TokenId],
) -> Vec<Arc<[u32]>> {
    let mut preview = constraint.fork();
    let mut poisoned = false;
    let mut out = Vec::with_capacity(proposal.len() + 1);
    for row in 0..=proposal.len() {
        out.push(Constraint::mask(&preview).unwrap());
        if row < proposal.len() && !poisoned {
            match preview.advance(&proposal[row..row + 1]) {
                Ok(next) => preview = next,
                Err(_) => poisoned = true,
            }
        }
    }
    out
}

fn expand_preview(masks: &[Option<Arc<[u32]>>], projection: usize) -> Vec<Vec<u32>> {
    let mut full = vec![u32::MAX; projection.div_ceil(32)];
    if projection % 32 != 0 {
        *full.last_mut().unwrap() = (1u32 << (projection % 32)) - 1;
    }
    masks
        .iter()
        .map(|entry| match entry {
            Some(bits) => bits.to_vec(),
            None => full.clone(),
        })
        .collect()
}

#[test]
fn tag_aware_slicer_matches_simple_slicer_bit_exact() {
    let table = MultiTokenTable::new(true);
    let projection = table.len() + 5;
    let limits = CacheLimits {
        entries: 0,
        bytes: 0,
    };
    let mut sliced = Vocabulary::new(table.clone(), projection, limits).unwrap();
    let mut simple = Vocabulary::new_with_simple_slicer(table, projection, limits).unwrap();

    const MINISTRAL_LIKE: &str = r#"root ::= text ("[TOOL_CALLS]" "[" item "]")?
text ::= | "[" open | [^[] text
open ::= | "[" open | "T" text | [^\[T] text
item ::= "\"" [^"]* "\""
"#;
    let grammars = [
        (
            REASONING_JSON,
            vec![
                "<t>thinking with \"quotes\" and\nnewlines<not-end</t>{\"k\":\"v\"}",
                "<t>bad<",
            ],
        ),
        (
            SCANNED_CALLS,
            vec!["free text\nwith spaces<c>(x)><c>((x))>", "bad<c>"],
        ),
        (
            MINISTRAL_LIKE,
            vec!["plain content\nwith <angles>[not-calls][TOOL_CALLS][\"ok\"]"],
        ),
    ];

    for (gbnf, traces) in grammars {
        let grammar = compile(gbnf).unwrap().grammar;
        for text in traces {
            assert_eq!(
                masks(&mut sliced, &grammar, text),
                masks(&mut simple, &grammar, text),
                "tag-aware slicer diverged from simple slicer on {text:?}"
            );
        }
    }
}

#[test]
fn preview_masks_matches_fork_stage_bit_exact_and_preserves_state() {
    let table = MultiTokenTable::new(true);
    let stop = table.stop_token();
    let unusable = TokenId(*table.unusable.iter().next().unwrap());
    let projection = table.len() + 7;
    let mut vocab = Vocabulary::new(
        table,
        projection,
        CacheLimits {
            entries: 0,
            bytes: 0,
        },
    )
    .unwrap();

    // 1. Valid proposal, invalid mid-proposal, unusable token, and premature stop.
    let grammar = compile(REASONING_JSON).unwrap().grammar;
    let base = vocab.bind(&grammar, &tokens("<t>")).unwrap();
    let untouched = base.fork();
    let proposals: Vec<Vec<TokenId>> = vec![
        vec![],
        tokens("hello world\n</t>{\"a\":\"b\"}"),
        tokens("ok</t>INVALID_TAIL"),
        vec![TokenId(b'a' as u32), unusable, TokenId(b'b' as u32)],
        vec![TokenId(b'a' as u32), stop, TokenId(b'b' as u32)],
        {
            let mut p = tokens("x</t>null");
            p.push(stop);
            p.push(TokenId(b'z' as u32));
            p
        },
    ];
    for proposal in &proposals {
        let expected: Vec<Vec<u32>> = reference_preview_masks(&base, proposal)
            .into_iter()
            .map(|m| m.to_vec())
            .collect();
        let actual_opts = base.preview_masks(proposal).unwrap();
        let actual = expand_preview(&actual_opts, projection);
        assert_eq!(actual, expected, "preview_masks mismatch for {proposal:?}");
        // Verify rollback restored exact original state and position.
        assert_eq!(base.position(), untouched.position());
        assert_eq!(base.stopped(), untouched.stopped());
        assert_eq!(base.accepting().unwrap(), untouched.accepting().unwrap());
        assert_eq!(
            Constraint::mask(&base).unwrap().as_ref(),
            Constraint::mask(&untouched).unwrap().as_ref()
        );
        assert_eq!(
            base.forced(8).unwrap(),
            untouched.forced(8).unwrap()
        );
    }
    // Consecutive identical free-text masks reuse the same Arc allocation.
    let free_text = base.preview_masks(&tokens("abcd")).unwrap();
    assert!(Arc::ptr_eq(
        free_text[0].as_ref().unwrap(),
        free_text[1].as_ref().unwrap()
    ));
    assert!(Arc::ptr_eq(
        free_text[1].as_ref().unwrap(),
        free_text[4].as_ref().unwrap()
    ));

    // 2. Finite grammar: stop after last content token (parser stops on content token),
    //    and preview when already stopped or already terminal.
    let finite = compile(r#"root ::= "ab""#).unwrap().grammar;
    let state = vocab.bind(&finite, &[]).unwrap();
    let finite_proposals = [
        vec![TokenId(b'a' as u32), TokenId(b'b' as u32), stop, TokenId(b'c' as u32)],
        vec![TokenId(b'a' as u32), stop, TokenId(b'b' as u32)],
    ];
    for proposal in &finite_proposals {
        let expected: Vec<Vec<u32>> = reference_preview_masks(&state, proposal)
            .into_iter()
            .map(|m| m.to_vec())
            .collect();
        let actual = expand_preview(&state.preview_masks(proposal).unwrap(), projection);
        assert_eq!(actual, expected);
    }
    // Already at end-of-grammar (parser stopped, not yet terminal):
    let at_end = state.advance(&tokens("ab")).unwrap();
    let end_proposal = [stop, TokenId(b'x' as u32)];
    let expected: Vec<Vec<u32>> = reference_preview_masks(&at_end, &end_proposal)
        .into_iter()
        .map(|m| m.to_vec())
        .collect();
    assert_eq!(
        expand_preview(&at_end.preview_masks(&end_proposal).unwrap(), projection),
        expected
    );
    // Still accepts stop after previewing.
    let terminal = at_end.advance(&[stop]).unwrap();
    assert!(terminal.stopped());
    let term_proposal = [TokenId(b'a' as u32), stop];
    let expected: Vec<Vec<u32>> = reference_preview_masks(&terminal, &term_proposal)
        .into_iter()
        .map(|m| m.to_vec())
        .collect();
    assert_eq!(
        expand_preview(&terminal.preview_masks(&term_proposal).unwrap(), projection),
        expected
    );
}

#[test]
fn unconstrained_projection_returns_none_mask_in_preview() {
    // ByteTable with exact projection == table.len() (all 257 tokens usable, no padding).
    // Note: bytes 0..=127 + valid UTF-8 sequences; use a small ASCII table so `.*`
    // allows literally every token in `0..projection` including EOS.
    struct AsciiTable {
        bytes: Vec<Vec<u8>>,
        stops: BTreeSet<TokenId>,
    }
    impl TokenTable for AsciiTable {
        fn len(&self) -> usize {
            self.bytes.len()
        }
        fn bytes(&self, token: TokenId) -> Option<&[u8]> {
            self.bytes.get(token.0 as usize).map(Vec::as_slice)
        }
        fn stop_tokens(&self) -> &BTreeSet<TokenId> {
            &self.stops
        }
        fn is_special(&self, token: TokenId) -> bool {
            self.stops.contains(&token)
        }
        fn encode(&self, text: &str) -> Result<Vec<TokenId>, String> {
            Ok(text
                .bytes()
                .map(|b| TokenId((b - b'a') as u32))
                .collect())
        }
    }
    let mut bytes: Vec<Vec<u8>> = (b'a'..=b'z').map(|b| vec![b]).collect();
    let stop = TokenId(bytes.len() as u32);
    bytes.push(b"<eos>".to_vec());
    let table = Arc::new(AsciiTable {
        bytes,
        stops: BTreeSet::from([stop]),
    });
    let exact_proj = table.len();
    let mut vocab = Vocabulary::new(
        table.clone(),
        exact_proj,
        CacheLimits {
            entries: 0,
            bytes: 0,
        },
    )
    .unwrap();
    let any = compile(r#"root ::= [a-z]*"#).unwrap().grammar;
    let state = vocab.bind(&any, &[]).unwrap();
    let preview = state
        .preview_masks(&[TokenId(0), TokenId(1), TokenId(2)])
        .unwrap();
    assert_eq!(preview.len(), 4);
    assert!(
        preview.iter().all(Option::is_none),
        "all tokens in 0..projection are allowed, so preview must return None"
    );

    // With padded projection (unusable tokens beyond table.len()), must stay Some.
    let mut padded_vocab = Vocabulary::new(
        table,
        exact_proj + 1,
        CacheLimits {
            entries: 0,
            bytes: 0,
        },
    )
    .unwrap();
    let padded_state = padded_vocab.bind(&any, &[]).unwrap();
    let padded_preview = padded_state.preview_masks(&[TokenId(0)]).unwrap();
    assert!(padded_preview.iter().all(Option::is_some));
}

#[test]
fn cached_forced_tokens_are_consistent_and_respect_limit() {
    let mut vocab = vocabulary();
    let grammar = compile(r#"root ::= "hello" ("a" | "b")"#).unwrap().grammar;
    let state = vocab.bind(&grammar, &[]).unwrap();
    assert_eq!(state.forced(2).unwrap(), tokens("he"));
    assert_eq!(state.forced(5).unwrap(), tokens("hello"));
    assert_eq!(state.forced(10).unwrap(), tokens("hello"));
    let next = state.advance(&tokens("hello")).unwrap();
    assert!(next.forced(8).unwrap().is_empty());
    assert!(next.forced(8).unwrap().is_empty());
}

#[test]
fn terms_absorb_redundant_space_and_left_factor_alternations_with_slicer_hits() {
    // 1. Exact language + bit-exact mask equivalence against the character oracle
    //    for both redundant space absorption around repeats and common-prefix
    //    left-factoring across alternatives.
    const REDUNDANT_SPACE_AND_ALT: &str = r#"root ::= "<t>" space body "</t>" space text calls | "<t>" space body "</t>" space text | "<t>" space body
body ::= | [^<] body | "<" body_open
body_open ::= | [^/<] body | "<" body_open | "/" body_slash
body_slash ::= | [^t<] body | "<" body_open | "t" body_t
body_t ::= | [^><] body | "<" body_open
text ::= [a-zA-Z0-9_ ():=,.\n\t-]*
calls ::= "<call>" [a-z]+ "</call>"
space ::= | " " | "\n"{1,2} [ \t]{0,20}
"#;
    let report = check_language(
        REDUNDANT_SPACE_AND_ALT,
        &[
            "<t>\nthinking\n</t>\ndef f(x):\n    return x\n",
            "<t>ok</t>  hello  <call>run</call>",
            "<t>unclosed reasoning",
            "<t></t><call>go</call>",
        ],
        &[
            "<t>ok</t>hello<call>123</call>",
            "<t>ok</t><call></call>",
            "no open tag",
        ],
    );
    assert_eq!(report.character_lexemes, 0, "{report:?}");

    // 2. Verify slicer hits and bias_cache hits (zero full-trie fallbacks) on a
    //    2,000+-token vocabulary across whitespace <-> code transitions after `</t>`.
    const TAG_FREE_UNFACTORED: &str = r#"root ::= "<t>" space body "</t>" space content calls | "<t>" space body "</t>" space content | "<t>" space body
body ::= | [^<] body | "<" body_open
body_open ::= | [^/<] body | "<" body_open | "/" body_slash
body_slash ::= | [^t<] body | "<" body_open | "t" body_t
body_t ::= | [^><] body | "<" body_open
content ::= | [^<] content | "<" c_open
c_open ::= | [^c<] content | "<" c_open | "c" c_c
c_c ::= | [^><] content | "<" c_open
calls ::= "<c>" [a-z]+ "</c>"
space ::= | " " | "\n"{1,2} [ \t]{0,20}
"#;
    let table = MultiTokenTable::new(false);
    let projection = table.len();
    let mut vocab = Vocabulary::new(
        table,
        projection,
        CacheLimits {
            entries: 0,
            bytes: 0,
        },
    )
    .unwrap();
    let grammar = compile(TAG_FREE_UNFACTORED).unwrap().grammar;
    let mut state = vocab.bind(&grammar, &tokens("<t>")).unwrap();

    // Advance through reasoning and closing tag into code with whitespace transitions.
    state = state.advance(&tokens("plan\n</t>")).unwrap();
    let _ = Constraint::mask(&state).unwrap();
    let first_after_close = state.last_step_stats().unwrap();
    assert!(
        first_after_close.slices_applied >= 1,
        "left-factored content branch must hit slicer after </t>, got {first_after_close:?}"
    );
    assert!(
        first_after_close.trie_nodes_walked < 400,
        "slicer must avoid full-trie walk (>4000 nodes), got {first_after_close:?}"
    );

    // Every subsequent code and whitespace token stays in the same DFA state:
    // bias_cache hits with 0 trie nodes walked (zero full-trie fallbacks).
    let code = "def merge_sort(arr):\n    return arr\n\n    # done\n";
    let mut cache_hits = 0usize;
    for tok in tokens(code) {
        state = state.advance(&[tok]).unwrap();
        let _ = Constraint::mask(&state).unwrap();
        let stats = state.last_step_stats().unwrap();
        if stats.trie_nodes_walked == 0 {
            cache_hits += 1;
        } else {
            assert!(
                stats.slices_applied >= 1 && stats.trie_nodes_walked < 400,
                "unexpected full-trie walk on token {tok:?}: {stats:?}"
            );
        }
    }
    assert!(
        cache_hits >= code.len() - 1,
        "expected bias_cache hits across whitespace/code transitions, got {cache_hits}/{}",
        code.len()
    );
}


#[test]
fn literal_del_control_character_compiles_and_matches_exactly() {
    let gbnf = "root ::= \"a\\u007Fb\"\n";
    let report = check_language(gbnf, &["a\x7fb"], &["ab", "a b", "a\\u007Fb"]);
    assert_eq!(report.character_lexemes, 0);
}

#[test]
fn loop_factored_right_oriented_rendering_bounds_earley_row_items() {
    // Models the structural shape of Muse-Glimmer-1.5 (#897): a multi-branch
    // root with optional trailing parallel tool calls and tools whose schemas
    // contain chains of optional recursive JSON object fields. Under pure
    // left-oriented rendering, row 0 predicts every edge in `r0` simultaneously
    // and overflows llguidance's 2,000-item row limit; with loop-factored
    // right-oriented rendering and optional-tail sharing, row items stay tiny.
    let mut gbnf = String::from(
        r#"start ::= "<|start|>assistant"
analysis ::= " to=self<|message|>" until-eom "<|eom|>"
until-eom ::= | "<" u1 | [^<] until-eom
u1 ::= | "<" u1 | "|" u2 | [^<|] until-eom
u2 ::= | "<" u1 | "e" u3 | [^<e] until-eom
u3 ::= | "<" u1 | "o" u4 | [^<o] until-eom
u4 ::= | "<" u1 | "m" u5 | [^<m] until-eom
u5 ::= | "<" u1 | "|" u6 | [^<|] until-eom
u6 ::= | "<" u1 | [^<>] until-eom
final ::= " to=user"? "<|message|>" until-eom
root ::= (start analysis)* start (tool-call | final ("<|eom|>" start tool-call)?)
tool-call ::= (tool-0 | tool-1) ("<|eom|>" start (tool-0 | tool-1))*
tool-0 ::= " to=big<|message|><call>" (arg-0 | arg-1)* "</call>"
tool-1 ::= " to=grid<|message|><call>" grid-schema "</call>"
arg-0 ::= "<p=a>" big-obj "</p>"
arg-1 ::= "<p=b>" string "</p>"
"#,
    );
    // 14 optional object properties in `big-obj` (creates a dense optional DAG
    // of calls to recursive `object`).
    gbnf.push_str("big-obj ::= \"{\"");
    for i in 0..14 {
        gbnf.push_str(&format!(" (\"k{i}:\" object \",\")?"));
    }
    gbnf.push_str(" \"}\"\n");
    // Nested bounded repetition (`{0,2}` x `{1,3}`) with optional `object` calls,
    // matching `ask_user`'s questions/options schema.
    gbnf.push_str(
        r#"grid-schema ::= "[" grid-item ("," grid-item){0,2} "]"
grid-item ::= "{" opt-item ("," opt-item){1,3} "}"
opt-item ::= "{" "l:" string ("," "p:" object)? "}"
object ::= "{" (string ":" value ("," string ":" value)*)? "}"
value ::= object | string | "1"
string ::= "\"" [a-z0-9_]* "\""
"#,
    );

    let compiled = compile(&gbnf).unwrap();
    assert_eq!(compiled.report.character_lexemes, 0, "{:?}", compiled.report);
    assert_eq!(compiled.report.exhausted_questions, 0, "{:?}", compiled.report);

    // Must bind and advance through every branch under a tight 128-item row limit
    // (16x below llguidance's default 2,000-item limit).
    let mut strict_vocab = Vocabulary::new_with_row_limit(
        ByteTable::new(),
        264,
        CacheLimits {
            entries: 0,
            bytes: 0,
        },
        128,
    )
    .unwrap();
    let prefix = tokens("<|start|>assistant");
    let valid_completions = [
        " to=user<|message|>hello",
        " to=self<|message|>plan<|eom|><|start|>assistant to=big<|message|><call><p=a>{k0:{\"x\":1},k13:{},}</p></call>",
        " to=grid<|message|><call>[{{l:\"a\",p:{\"k\":1}},{l:\"b\"}}]</call>",
        " to=user<|message|>hi<|eom|><|start|>assistant to=big<|message|><call><p=b>\"ok\"</p></call><|eom|><|start|>assistant to=grid<|message|><call>[{{l:\"a\"},{l:\"b\",p:{}}}]</call>",
    ];
    for completion in valid_completions {
        let mut state = strict_vocab
            .bind(&compiled.grammar, &prefix)
            .unwrap_or_else(|e| panic!("strict bind failed for {completion:?}: {e}"));
        let mut input = tokens(completion);
        input.push(TokenId(256));
        for tok in input {
            state = state
                .advance(&[tok])
                .unwrap_or_else(|e| panic!("strict advance failed on {completion:?}: {e}"));
        }
    }

    // Also verify bit-exact equivalence with the character-level oracle.
    let mut oracle_vocab = vocabulary();
    let oracle = compile_characters(&gbnf).unwrap();
    for sample in [
        "<|start|>assistant to=user<|message|>ok",
        "<|start|>assistant to=big<|message|><call><p=a>{k0:{},k13:{\"a\":\"b\"},}</p></call>",
        "<|start|>assistant to=grid<|message|><call>[{{l:\"a\"},{l:\"b\",p:{\"x\":1}}}]</call>",
    ] {
        assert!(accepts(&mut oracle_vocab, &compiled.grammar, sample));
        assert!(accepts(&mut oracle_vocab, &oracle, sample));
        assert_eq!(
            masks(&mut oracle_vocab, &compiled.grammar, sample),
            masks(&mut oracle_vocab, &oracle, sample),
            "mask mismatch on {sample:?}"
        );
    }
    assert!(!accepts(
        &mut oracle_vocab,
        &compiled.grammar,
        "<|start|>assistant to=unknown<|message|><call></call>"
    ));
}

#[test]
fn left_recursive_factored_loops_stay_bounded_over_long_repetitions() {
    // 2,500 iterations exceed llguidance's default 2,000-item row limit if a
    // loop is rendered right-recursively. Left-recursive loop factoring keeps
    // Earley row items O(1) across arbitrarily many iterations.
    let gbnf = r#"root ::= array
array ::= "[" (value ("," value)*)? "]"
value ::= array | "1"
"#;
    let compiled = compile(gbnf).unwrap();
    assert_eq!(compiled.report.character_lexemes, 0);

    let mut strict_vocab = Vocabulary::new_with_row_limit(
        ByteTable::new(),
        264,
        CacheLimits {
            entries: 0,
            bytes: 0,
        },
        64,
    )
    .unwrap();
    let mut long_array = String::with_capacity(5002);
    long_array.push('[');
    for i in 0..2500 {
        if i > 0 {
            long_array.push(',');
        }
        long_array.push('1');
    }
    long_array.push(']');

    let mut state = strict_vocab.bind(&compiled.grammar, &[]).unwrap();
    let mut input = tokens(&long_array);
    input.push(TokenId(256));
    // Advance in chunks to verify every intermediate row and the closing `]`
    // row stay below 64 items.
    for chunk in input.chunks(64) {
        state = state
            .advance(chunk)
            .unwrap_or_else(|e| panic!("long left-recursive loop failed: {e}"));
    }
}

#[test]
fn irreducible_multi_entry_scc_renders_exact_language() {
    // Hand-crafted Earley rule with a 2-entry, 2-exit irreducible cycle
    // (0 -> 2, 0 -> 3, 2 <-> 3, 2 -> 1, 3 -> 1) exercising the left-oriented
    // fallback in `lark::render`.
    let mut terms = terminal::Terms::new();
    let a = terms.literal("a");
    let b = terms.literal("b");
    let c = terms.literal("c");
    let d = terms.literal("d");
    let e = terms.literal("e");
    let f = terms.literal("f");
    let lex = |from, to, term| lexeme::Edge {
        from,
        to,
        kind: lexeme::EdgeKind::Lexeme {
            lexeme: term,
            region: term,
        },
    };
    let plan = lexeme::Plan::from_rules_for_test(vec![lexeme::Earley {
        boundaries: 4,
        edges: vec![
            lex(0, 2, a),
            lex(0, 3, b),
            lex(2, 3, c),
            lex(3, 2, d),
            lex(2, 1, e),
            lex(3, 1, f),
        ],
        key: None,
        call_ancestors: Vec::new(),
        flattened_rules: BTreeSet::new(),
    }]);
    let rendered = lark::render(&plan, &terms);
    let grammar = Grammar {
        lark: rendered.lark,
    };
    let mut vocab = vocabulary();
    for valid in ["ae", "bf", "acf", "bde", "acde", "bdcf", "acdcde"] {
        assert!(accepts(&mut vocab, &grammar, valid), "should accept {valid}");
    }
    for invalid in ["", "a", "b", "af", "be", "ace", "bdf", "acdf"] {
        assert!(
            !accepts(&mut vocab, &grammar, invalid),
            "should reject {invalid}"
        );
    }
}

#[test]
fn unfolding_recursive_dispatch_keeps_regular_siblings_word_level() {
    // `value` is a non-self-recursive `Alt` dispatch rule in the `value`/`object`/`array`
    // SCC. Unfolding it outside its SCC lets regular siblings (`null`, `boolean`, `string`)
    // merge cleanly with its own regular alternatives without hiding behind a recursive call.
    const PREAMBLE_VALUE_OR_NULL: &str = r#"root ::= text "[T]" tool-call
text ::= | "[" t1 | [^\[] text
t1 ::= | "[" t1 | "T" t2 | [^\[T] text
t2 ::= | "[" t1 | [^\[\]] text
tool-call ::= "probe_0[ARGS]{\"x\":" (value | null) "}"
value ::= object | array | string | number | boolean | null
object ::= "{" (string ":" value ("," string ":" value)*)? "}"
array ::= "[" (value ("," value)*)? "]"
string ::= "\"" [^"]* "\""
number ::= [0-9]+
boolean ::= "true" | "false"
null ::= "null"
"#;

    let report = check_language(
        PREAMBLE_VALUE_OR_NULL,
        &[
            r#"[T]probe_0[ARGS]{"x":null}"#,
            r#"plan [not a tag][T]probe_0[ARGS]{"x":true}"#,
            r#"say [T ok[T]probe_0[ARGS]{"x":"hello"}"#,
            r#"[T]probe_0[ARGS]{"x":42}"#,
            r#"[T]probe_0[ARGS]{"x":[1,null,{"k":[false]}]}"#,
            r#"[T]probe_0[ARGS]{"x":{"a":"b","c":[]}}"#,
        ],
        &[
            r#"[T]probe_0[ARGS]{}"#,
            r#"[T]probe_0[ARGS]{"x":}"#,
            r#"[T]probe_0[ARGS]{"x":{"a":}}"#,
            r#"[T]probe_0[ARGS]{"x":[1,]}"#,
        ],
    );
    assert_eq!(report.scanners, 1, "{report:?}");
    assert_eq!(report.character_lexemes, 0, "{report:?}");

    // Also verify multiple regular siblings alongside `value` (as in 6-branch `anyOf`).
    const MULTI_SIBLING: &str = r#"root ::= "{" "\"v\":" (value | null | boolean | string) "}"
value ::= object | array | string | number | boolean | null
object ::= "{" (string ":" value ("," string ":" value)*)? "}"
array ::= "[" (value ("," value)*)? "]"
string ::= "\"" [^"]* "\""
number ::= [0-9]+
boolean ::= "true" | "false"
null ::= "null"
"#;

    let report = check_language(
        MULTI_SIBLING,
        &[
            r#"{"v":null}"#,
            r#"{"v":false}"#,
            r#"{"v":"abc"}"#,
            r#"{"v":123}"#,
            r#"{"v":[1,{"k":"v"}]}"#,
        ],
        &[r#"{"v":}"#, r#"{"v":tru}"#, r#"{"v":[}"#],
    );
    assert_eq!(report.character_lexemes, 0, "{report:?}");
}

#[test]
fn overlapping_regular_and_recursive_branches_preserve_scanner_lexemes() {
    // 1. Standalone `closed_obj | object` and `array<string> | array`.
    const STANDALONE_CLOSED_OR_OPEN_OBJ: &str = r#"root ::= closed-obj | object
closed-obj ::= "{" "\"a\"" ":" string "}"
object ::= "{" (string ":" value ("," string ":" value)*)? "}"
array ::= "[" (value ("," value)*)? "]"
value ::= object | array | string | number | "null"
string ::= "\"" [^"]* "\""
number ::= [0-9]+
"#;

    let report = check_language(
        STANDALONE_CLOSED_OR_OPEN_OBJ,
        &[
            r#"{"a":"x"}"#,
            r#"{}"#,
            r#"{"a":1,"b":[2,{"c":null}]}"#,
            r#"{"other":"y"}"#,
        ],
        &[r#"{"a":}"#, r#"{"a":"x""#, r#"[]"#, r#""str""#],
    );
    assert_eq!(report.character_lexemes, 0, "{report:?}");

    const STANDALONE_STR_ARRAY_OR_ARRAY: &str = r#"root ::= str-array | array
str-array ::= "[" (string ("," string)*)? "]"
array ::= "[" (value ("," value)*)? "]"
object ::= "{" (string ":" value ("," string ":" value)*)? "}"
value ::= object | array | string | number | "null"
string ::= "\"" [^"]* "\""
number ::= [0-9]+
"#;

    let report = check_language(
        STANDALONE_STR_ARRAY_OR_ARRAY,
        &[
            r#"[]"#,
            r#"["a","b"]"#,
            r#"[1,"a",{"k":[null]}]"#,
            r#"[[1,2]]"#,
        ],
        &[r#"["a",]"#, r#"["a""#, r#"{}"#, r#"123"#],
    );
    assert_eq!(report.character_lexemes, 0, "{report:?}");

    // 2. Behind an `until`-style scanner preamble with structural tool rules
    //    (conflict-driven unflattening keeps the scanner fused with its delimiter
    //    while isolating the local `anyOf` overlap).
    const SCANNED_STRUCTURAL_OVERLAP: &str = r#"root ::= text tool-call
text ::= | "<" u1 | [^<] text
u1 ::= | "<" u1 | "c" u2 | [^<c] text
u2 ::= | "<" u1 | [^<>] text
tool-call ::= "<c>" tool-0
tool-0 ::= "probe:" tool-0-arg
tool-0-arg ::= "{" "\"o\"" ":" (closed-obj | object) "," "\"a\"" ":" (str-array | array) "}"
closed-obj ::= "{" "\"a\"" ":" string "}"
str-array ::= "[" (string ("," string)*)? "]"
object ::= "{" (string ":" value ("," string ":" value)*)? "}"
array ::= "[" (value ("," value)*)? "]"
value ::= object | array | string | number | "null"
string ::= "\"" [^"]* "\""
number ::= [0-9]+
"#;

    let report = check_language(
        SCANNED_STRUCTURAL_OVERLAP,
        &[
            r#"<c>probe:{"o":{"a":"v"},"a":["x","y"]}"#,
            r#"thinking <not-tag> <c ok<c>probe:{"o":{"k":[1,{"n":null}]},"a":[1,[]]}"#,
            r#"<c>probe:{"o":{},"a":[]}"#,
        ],
        &[
            r#"<c>probe:{"o":1,"a":[]}"#,
            r#"<c>probe:{"o":{},"a":{}}"#,
            r#"no delimiter"#,
            r#"<c>probe:{"o":{"a":"v"}}"#,
        ],
    );
    assert_eq!(report.scanners, 1, "{report:?}");
    assert_eq!(
        report.character_lexemes,
        0,
        "{report:?}\n{}",
        compile(SCANNED_STRUCTURAL_OVERLAP).unwrap().grammar.lark()
    );
    assert!(
        report.earley_rules < 20,
        "scanner must not explode into character rules: {report:?}"
    );

    // 3. Directly behind an `until`-style scanner preamble with NO intermediate
    //    structural rule (tests incremental step-down keeping `text "<c>"` fused).
    const SCANNED_DIRECT_OVERLAP: &str = r#"root ::= text "<c>" (closed-obj | object)
text ::= | "<" u1 | [^<] text
u1 ::= | "<" u1 | "c" u2 | [^<c] text
u2 ::= | "<" u1 | [^<>] text
closed-obj ::= "{" "\"a\"" ":" string "}"
object ::= "{" (string ":" value ("," string ":" value)*)? "}"
array ::= "[" (value ("," value)*)? "]"
value ::= object | array | string | number | "null"
string ::= "\"" [^"]* "\""
number ::= [0-9]+
"#;

    let report = check_language(
        SCANNED_DIRECT_OVERLAP,
        &[
            r#"<c>{"a":"v"}"#,
            r#"free <text> <c x<c>{"k":[1,{"z":null}]}"#,
            r#"<c>{}"#,
        ],
        &[r#"<c>[]"#, r#"<c>{"a":}"#, r#"free text"#],
    );
    assert_eq!(report.scanners, 1, "{report:?}");
    assert_eq!(report.character_lexemes, 0, "{report:?}");
    assert!(
        report.earley_rules < 20,
        "direct scanner overlap must stay word-level: {report:?}"
    );
}

/// Regression: production worker threads run under `seismic_threads`'s
/// abort-on-panic hook (`Panics::ENDS`). `Regexes::ask` must enter
/// `seismic_threads::recoverable` (not raw `std::panic::catch_unwind`) so any
/// upstream `derivre 0.3.12` `trie_rec` panic during overlapping `anyOf` +
/// unconstrained `additionalProperties` tool-schema compilation unwinds cleanly
/// into a sound fallback instead of aborting the server process with `SIGABRT`.
#[test]
fn overlapping_anyof_compilation_survives_production_panic_policy() {
    const OVERLAPPING_ANYOF_TOOL_GRAMMAR: &str = r#"root ::= text tool-call
text ::= | "<" u1 | [^<] text
u1 ::= | "<" u1 | "t" u2 | [^<t] text
u2 ::= | "<" u1 | [^<>] text
tool-call ::= "<t>" tool-0 "</t>"
tool-0 ::= "{\"name\":\"query_records\",\"arguments\":" tool-0-arg "}"
tool-0-arg ::= "{" "\"nullable_any\"" ":" (value | "null") "," "\"mixed_container\"" ":" (closed-obj | object | array | "null") "," "\"extra_meta\"" ":" nested-object "}"
closed-obj ::= "{" "\"id\"" ":" string "," "\"tags\"" ":" str-array "}"
str-array ::= "[" (string ("," string)*)? "]"
nested-object ::= "{" (string ":" object ("," string ":" object)*)? "}"
object ::= "{" (string ":" value ("," string ":" value)*)? "}"
array ::= "[" (value ("," value)*)? "]"
value ::= object | array | string | number | "true" | "false" | "null"
string ::= "\"" ([^"\\] | "\\" ["\\/bfnrt])* "\""
number ::= "-"? [0-9]+ ("." [0-9]+)?
"#;

    let compiled = seismic_threads::spawn("grammar-ends-policy", || {
        compile(OVERLAPPING_ANYOF_TOOL_GRAMMAR)
    })
    .expect("spawn production-policy thread")
    .join()
    .expect("thread must not panic or abort on overlapping anyOf tool schema")
    .expect("overlapping anyOf tool schema must compile cleanly");
    assert!(
        !compiled.grammar.lark().is_empty(),
        "compiled grammar must be non-empty"
    );
}
