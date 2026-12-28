//! Jinja features renders equal to `transformers`' chat-template environment
//! (Jinja2 with loop controls and its own `tojson`), one feature per test.
//! The expected text is what that environment renders for each source.
use magnitude_templates::Template;

fn render(source: &str) -> String {
    Template::new(source, &Default::default())
        .unwrap()
        .render(&Default::default(), 0)
        .unwrap()
}

#[test]
fn unary_minus_supports_negative_namespace_values_and_indices() {
    assert_eq!(
        render(
            "{% set state = namespace(idx=-1) %}\
             {{ state.idx }} {{ ['first', 'last'][-1] }} {{ 'abcdef'[-3:-1] }}"
        ),
        "-1 last de"
    );
}

#[test]
fn unary_minus_accepts_nemochonk_conditional_fallback() {
    assert_eq!(
        render(
            "{% set ns = namespace(strip_idx=0) %}\
             {% set ns.strip_idx = 3 if false else -1 %}{{ ns.strip_idx }}"
        ),
        "-1"
    );
}

#[test]
fn unary_minus_preserves_arithmetic_and_filter_precedence() {
    assert_eq!(
        render("{{ 8 - -2 }} {{ -2 * 3 + 1 }} {{ -(-2.5) }} {{ -2 | abs }}"),
        "10 -5 2.5 2"
    );
}

#[test]
fn unary_minus_negates_non_literal_operands() {
    assert_eq!(
        render(
            "{% set x = 2 %}{% set a = {'b': 3} %}\
             {{ -x | abs }} {{ -a.b }} {{ --1 }} {{ 1 - -x }} {{ not -1 }}"
        ),
        "2 -3 1 3 False"
    );
}

#[test]
fn loop_controls_leave_the_innermost_loop() {
    assert_eq!(
        render(
            "{% for x in [1, 2, 3, 4] %}{% if x == 2 %}{% continue %}{% endif %}\
             {% if x == 4 %}{% break %}{% endif %}{{ x }}{% endfor %}"
        ),
        "13"
    );
    assert_eq!(
        render(
            "{% for x in [1, 2] %}{% for y in [1, 2, 3] %}{% if y > x %}{% break %}{% endif %}\
             {{ x }}{{ y }} {% endfor %}{% endfor %}"
        ),
        "11 21 22 "
    );
}

/// A loop's `else` runs only when the loop has no iteration, never after
/// iterations that all `continue` or one that `break`s.
#[test]
fn a_loops_else_runs_only_without_an_iteration() {
    assert_eq!(render("{% for x in [] %}{{ x }}{% else %}none{% endfor %}"), "none");
    assert_eq!(render("{% for x in [1, 2] if x > 2 %}{{ x }}{% else %}none{% endfor %}"), "none");
    assert_eq!(render("{% for x in [1, 2] %}{% continue %}{% else %}none{% endfor %}"), "");
    assert_eq!(render("{% for x in [1, 2] %}{% break %}{% else %}none{% endfor %}"), "");
}

/// An assignment in a loop body lasts until its iteration ends: the next
/// iteration and the code after the loop see the value from before the loop.
#[test]
fn each_loop_iteration_has_its_own_scope() {
    assert_eq!(
        render(
            "{% set kept = 'outer' %}{% for x in [1, 2, 3] %}\
             {% if x == 1 %}{% set fresh = 'one' %}{% set kept = 'one' %}{% endif %}\
             {{ x }}:{{ fresh is defined }},{{ kept }} {% endfor %}{{ fresh is defined }},{{ kept }}"
        ),
        "1:True,one 2:False,outer 3:False,outer False,outer"
    );
    assert_eq!(
        render(
            "{% for x in [1, 2] %}{% for y in [1, 2] %}{% if y == 1 %}{% set inner = x %}{% endif %}\
             {{ inner is defined }} {% endfor %}{% set outer = x %}{% endfor %}"
        ),
        "True False True False "
    );
}

#[test]
fn namespaces_carry_assignments_out_of_loops_and_macros() {
    assert_eq!(
        render(
            "{% set ns = namespace(n=0, xs=[]) %}{% set y = 1 %}\
             {% for x in [1, 2, 3] %}{% set ns.n = ns.n + x %}{% set ns.xs = ns.xs + [x] %}\
             {% set y = x %}{% endfor %}{{ ns.n }} {{ ns.xs | join(',') }} {{ y }}"
        ),
        "6 1,2,3 1"
    );
    assert_eq!(
        render(
            "{% macro first_even(xs) %}{% set ns = namespace(found=none) %}\
             {% for x in xs %}{% if x % 2 == 0 %}{% set ns.found = x %}{% break %}{% endif %}\
             {% endfor %}{{ ns.found }}{% endmacro %}{{ first_even([3, 4, 6]) }}"
        ),
        "4"
    );
}

#[test]
fn capitalize_uppercases_the_first_character_and_lowercases_the_rest() {
    assert_eq!(
        render("{{ 'max' | capitalize }} {{ 'hIGH' | capitalize }} {{ '' | capitalize }}."),
        "Max High ."
    );
}

#[test]
fn tojson_escapes_non_ascii_only_when_asked() {
    assert_eq!(
        render(
            "{{ {'a': 'é', 'b': [1, '東京']} | tojson(ensure_ascii=False) }} \
             {{ 'é' | tojson(ensure_ascii=True) }} {{ 'é' | tojson }}"
        ),
        r#"{"a": "é", "b": [1, "東京"]} "\u00e9" "é""#
    );
}

/// `unique` keeps each item whose key is new, in order: by default the key of
/// a string is its lower case.
#[test]
fn unique_keeps_first_occurrences_by_case_folded_or_exact_key() {
    assert_eq!(
        render(
            "{{ ['b', 'A', 'a', 'B', 'c', 1, 1.0] | unique | join(',') }} \
             {{ ['b', 'A', 'a', 'B', 'b'] | unique(case_sensitive=true) | join(',') }} \
             {{ [{'k': 'x', 'v': 1}, {'k': 'X', 'v': 2}, {'k': 'y', 'v': 3}] \
                | unique(attribute='k') | map(attribute='v') | join(',') }} \
             {{ [{'k': 'x', 'v': 1}, {'k': 'X', 'v': 2}] \
                | unique(case_sensitive=true, attribute='k') | map(attribute='v') | join(',') }} \
             {{ ['a', 'b'] | unique | list | length }}"
        ),
        "b,A,c,1 b,A,a,B 1,3 1,2 2"
    );
}

/// Sorting is stable in either direction and, by default, compares strings
/// by their lower case.
#[test]
fn sort_is_stable_and_case_folded_unless_case_sensitive() {
    assert_eq!(
        render(
            "{{ ['b', 'A', 'a', 'B'] | sort | join(',') }} \
             {{ ['b', 'A', 'a', 'B'] | sort(case_sensitive=true) | join(',') }} \
             {{ ['b', 'A', 'a', 'B'] | sort(reverse=true) | join(',') }} \
             {{ [{'id': 'b', 'i': 0}, {'id': 'A', 'i': 1}, {'id': 'a', 'i': 2}] \
                | sort(attribute='id', case_sensitive=true) | map(attribute='i') | join(',') }} \
             {{ [{'id': 'b', 'i': 0}, {'id': 'A', 'i': 1}, {'id': 'a', 'i': 2}] \
                | sort(attribute='id') | map(attribute='i') | join(',') }} \
             {% for pair in [[2, 'x'], [1, 'y'], [2, 'z']] | sort(attribute=0) %}{{ pair[1] }}{% endfor %}"
        ),
        "A,a,b,B A,B,a,b b,B,A,a 1,2,0 1,2,0 yxz"
    );
}

#[test]
fn dictsort_min_and_max_fold_case_unless_case_sensitive() {
    assert_eq!(
        render(
            "{% for k, v in {'b': 1, 'B': 2, 'a': 3} | dictsort %}{{ k }}{% endfor %} \
             {% for k, v in {'b': 1, 'B': 2, 'a': 3} | dictsort(case_sensitive=true) %}{{ k }}{% endfor %} \
             {% for k, v in {'x': 'b', 'y': 'A', 'z': 'a'} | dictsort(by='value') %}{{ k }}{% endfor %} \
             {{ ['b', 'a', 'C'] | min }}{{ ['b', 'a', 'C'] | max }} \
             {{ ['b', 'a', 'C'] | min(case_sensitive=true) }}{{ ['b', 'a', 'C'] | max(case_sensitive=true) }} \
             {{ ([{'n': 2}, {'n': 5}, {'n': 1}] | max(attribute='n')).n }}"
        ),
        "abB Bab yzx aC Cb 5"
    );
}

#[test]
fn global_builtins_cover_dict_and_standard_python_helpers() {
    assert_eq!(
        render(
            "{{ dict() | tojson }} \
             {{ dict(a=1, b='x') | tojson }} \
             {{ dict({'a': 1, 'b': 2}, b=3, c=4) | tojson }} \
             {{ dict([('k', 1), ('m', 2)]) | tojson }}"
        ),
        r#"{} {"a": 1, "b": "x"} {"a": 1, "b": 3, "c": 4} {"k": 1, "m": 2}"#
    );
    assert_eq!(
        render(
            "{% for a, b in zip([1, 2, 3], ['x', 'y']) %}{{ a }}{{ b }}{% endfor %} \
             {% for i, v in enumerate(['a', 'b'], start=1) %}{{ i }}:{{ v }},{% endfor %} \
             {{ len([1, 2, 3]) }} {{ len('abcd') }} {{ len({'a': 1, 'b': 2}) }} \
             {{ str(42) }} {{ int('ff', 16) }} {{ int(3.9) }} {{ float('1.5') }} \
             {{ bool(0) }} {{ bool('hi') }} {{ list('ab') | join('-') }} {{ list({'x': 1, 'y': 2}) | join(',') }}"
        ),
        "1x2y 1:a,2:b, 3 4 2 42 255 3 1.5 False True a-b x,y"
    );
    assert_eq!(
        render(
            "{{ min(3, 1, 2) }} {{ max([3, 9, 2]) }} {{ min([], default=7) }} \
             {{ sum([1, 2, 3]) }} {{ sum([1, 2.5], 10) }} {{ sum([[1], [2]], []) | join(',') }} \
             {{ abs(-5) }} {{ abs(-2.5) }} {{ round(3.6) }} {{ round(3.14159, 2) }} \
             {{ sorted([3, 1, 2]) | join(',') }} {{ sorted([3, 1, 2], reverse=true) | join(',') }} \
             {{ reversed([1, 2, 3]) | join(',') }} \
             {{ any([0, '', 1]) }} {{ any([0, '']) }} {{ all([1, 'a']) }} {{ all([1, 0]) }}"
        ),
        "1 9 7 6 13.5 1,2 5 2.5 4 3.14 1,2,3 3,2,1 3,2,1 True False True False"
    );
}

#[test]
fn object_filters_do_not_shadow_object_keys() {
    assert_eq!(
        render(
            "{% set schema = {'default': 'fallback', 'length': 8, 'string': 'ok'} %}\
             {{ schema.default }} {{ schema.length }} {{ schema.string }} \
             {{ (schema | default({})).default }} {{ (missing | default({'k': 1})).k }} \
             {{ ({} | d({'k': 2}, boolean=true)).k }} {{ schema | length }} {{ schema | list | join(',') }}"
        ),
        "fallback 8 ok fallback 1 2 3 default,length,string"
    );
}

/// A float is written as Python writes it, in `tojson` and in output: the
/// shortest digits that read back as the same value.
#[test]
fn floats_are_written_with_the_shortest_digits_that_read_back() {
    assert_eq!(
        render(
            "{{ [37.566535, 126.9779692, 1234567.89, 2.0, 0.1] | tojson }} \
             {{ {'lat': 37.566535} | tojson }} {{ 126.9779692 | string }} \
             {{ 126.9779692 }} {{ 'x=' ~ 126.9779692 }} {{ [126.9779692, 2.0] | join(',') }} \
             {{ 0.1 + 0.2 }}"
        ),
        "[37.566535, 126.9779692, 1234567.89, 2.0, 0.1] {\"lat\": 37.566535} 126.9779692 \
         126.9779692 x=126.9779692 126.9779692,2.0 0.30000000000000004"
    );
    assert_eq!(
        render(
            "{{ [1000000000000000.0, 10000000000000000.0, 0.0001, 0.00001, 0.00000015] | tojson }} \
             {{ 0.00000015 }} {{ 100000000000000000000.0 }}"
        ),
        "[1000000000000000.0, 1e+16, 0.0001, 1e-05, 1.5e-07] 1.5e-07 1e+20"
    );
}

#[test]
fn tojson_sort_keys_and_from_json_roundtrip() {
    assert_eq!(
        render(
            "{{ {'b': 1, 'a': {'d': 2, 'c': 3}} | tojson(sort_keys=true) }} \
             {% set parsed = '{\"x\": 42, \"y\": [1, 2]}' | from_json %}\
             {{ parsed.x }}:{{ parsed.y | sum }}"
        ),
        r#"{"a": {"c": 3, "d": 2}, "b": 1} 42:3"#
    );
}

#[test]
fn select_reject_tests_and_array_filters() {
    assert_eq!(
        render(
            "{{ [0, 1, '', 'a'] | select | join(',') }} \
             {{ [0, 1, '', 'a'] | reject | length }} \
             {{ [1, 2, 3, 4] | select('odd') | join(',') }} \
             {{ [1, 2, 3, 4] | select('le', 2) | join(',') }} \
             {{ [1, 2, 3, 4] | reject('equalto', 3) | join(',') }} \
             {{ [{'a': 1}, {'b': 2}] | selectattr('a', 'defined') | map(attribute='a') | join(',') }} \
             {{ [{'k': 'x'}, {'k': 'y'}] | rejectattr('k', 'equalto', 'x') | map(attribute='k') | join(',') }} \
             {{ 2 is le(2) }} {{ 3 is le(2) }} {{ {} is iterable }} \
             {{ [{'n': 2}, {'n': 5}] | sum(attribute='n', start=1) }}"
        ),
        "1,a 2 1,3 1,2 1,2,4 1 y True False True 8"
    );
}

/// `map` with a filter name applies that filter to each item and passes it
/// the arguments after the name.
#[test]
fn map_applies_a_filter_by_name_to_each_item() {
    assert_eq!(
        render(
            "{{ ['string', 'null'] | map('upper') | list | tojson }} \
             {{ [' a ', 'b '] | map('trim') | join('|') }} \
             {{ ['a b', 'c d'] | map('replace', ' ', '_') | join(',') }} \
             {{ ['1', '2'] | map('int') | sum }} \
             {{ [[1, 2], [3]] | map('length') | join(',') }} \
             {{ [{'a': 1}, {'a': 2}] | map(attribute='a') | map('string') | join('+') }}"
        ),
        "[\"STRING\", \"NULL\"] a|b a_b,c_d 3 2,1 1+2"
    );
}

/// `trim` and the `strip` methods remove the whitespace Python's `str.strip`
/// removes, which is more than ASCII's, and read the characters to remove
/// as characters, not as bytes.
#[test]
fn trim_and_strip_remove_unicode_whitespace_and_whole_characters() {
    assert_eq!(
        render(
            "{% set s = '\u{3000}\u{a0}hello\u{2003}\u{202f}' %}\
             [{{ s | trim }}]|[{{ s.strip() }}]|[{{ s.lstrip() }}]|[{{ s.rstrip() }}]"
        ),
        "[hello]|[hello]|[hello\u{2003}\u{202f}]|[\u{3000}\u{a0}hello]"
    );
    assert_eq!(
        render("[{{ '\u{2028} a\u{a0}b\u{3000}c\u{200b}\u{85}\n' | trim }}]"),
        "[a\u{a0}b\u{3000}c\u{200b}]"
    );
    assert_eq!(
        render(
            "[{{ '\u{3001}hi\u{3002}' | trim('\u{3000}') }}]|\
             [{{ '\u{3000}\u{3001}hi\u{3000}' | trim('\u{3000}') }}]|\
             [{{ '日本日'.strip('日') }}]|[{{ 'éaé'.rstrip('é') }}]|[{{ '\n\nhi\n'.lstrip('\n') }}]"
        ),
        "[\u{3001}hi\u{3002}]|[\u{3001}hi]|[本]|[éa]|[hi\n]"
    );
}

#[test]
fn do_statement_and_mutating_dict_and_list_methods() {
    assert_eq!(
        render(
            "{% set d = {'a': 1} %}\
             {% do d.update({'b': 2}, c=3) %}\
             {% set popped = d.pop('b') %}\
             {% set missing = d.pop('z', 9) %}\
             {% set s1 = d.setdefault('a', 99) %}\
             {% set s2 = d.setdefault('d', 4) %}\
             {% set d2 = d.copy() %}\
             {% do d.clear() %}\
             {{ popped }},{{ missing }},{{ s1 }},{{ s2 }},{{ d | length }},{{ d2 | tojson(sort_keys=true) }}"
        ),
        r#"2,9,1,4,0,{"a": 1, "c": 3, "d": 4}"#
    );
    assert_eq!(
        render(
            "{% set xs = [1, 2] %}\
             {% do xs.extend([3, 2]) %}\
             {% do xs.insert(1, 9) %}\
             {% do xs.remove(2) %}\
             {% set ys = xs.copy() %}\
             {% set idx = xs.index(2) %}\
             {% set cnt = xs.count(2) %}\
             {% set total = xs | count %}\
             {% do xs.clear() %}\
             {{ idx }},{{ cnt }},{{ total }},{{ xs | length }},{{ ys | join(',') }}"
        ),
        "3,1,4,0,1,9,3,2"
    );
}

#[test]
fn string_methods_negative_indexing_and_char_loops() {
    assert_eq!(
        render(
            "{{ 'hello'[-1] }}{{ 'hello'[-5] }} \
             {{ 'banana'.find('na') }},{{ 'banana'.rfind('na') }},{{ 'banana'.count('na') }} \
             {{ 'a\\nb\\r\\nc\\n'.splitlines() | join('|') }} \
             {{ 'a\\nb'.splitlines(true) | length }} \
             {{ 'prefix_val'.removeprefix('prefix_') }},{{ 'val_suffix'.removesuffix('_suffix') }} \
             {{ 'foo.py'.endswith(('.rs', '.py')) }},{{ 'foo.py'.startswith(['bar', 'foo']) }} \
             {{ '  a  b\\tc  '.split() | join('|') }} \
             [{{ '  a  b  c  '.split(none, 1) | join('|') }}] \
             [{{ '  a  b  c  '.rsplit(none, 1) | join('|') }}] \
             {{ 'aaa'.replace('a', 'b', 2) }},{{ 'aaa'.replace('a', 'b', 0) }} \
             {{ ','.join(['x', 'y', 'z']) }} \
             {{ 'abc' | list | join('-') }} \
             {% for ch in 'xyz' %}[{{ ch }}]{% endfor %}"
        ),
        "oh 2,4,2 a|b|c 2 val,val True,True a|b|c [a|b  c  ] [  a  b|c] bba,aaa x,y,z a-b-c [x][y][z]"
    );
}

fn try_render(source: &str) -> Result<String, magnitude_templates::Error> {
    let tmpl = Template::new(source, &Default::default())?;
    tmpl.render(&Default::default(), 0)
}

#[test]
fn arithmetic_traps_and_overflows_return_errors_instead_of_crashing() {
    // Issue #482 PoC #1: division/modulo by zero in `is divisibleby`
    assert!(try_render("{{ 7 is divisibleby 0 }}").is_err());
    // INT64_MIN % -1 would trap with SIGFPE on x86_64 if unguarded
    assert_eq!(
        render("{{ -9223372036854775808 is divisibleby(-1) }}"),
        "True"
    );

    // Binary `/` and `%` by zero
    assert!(try_render("{{ 1 / 0 }}").is_err());
    assert!(try_render("{{ 1 % 0 }}").is_err());

    // Signed integer negation / abs overflow on INT64_MIN
    assert!(try_render("{{ -(-9223372036854775808) }}").is_err());
    assert!(try_render("{{ abs(-9223372036854775808) }}").is_err());
    assert!(try_render("{{ (-9223372036854775808) | abs }}").is_err());

    // Extreme slice steps must not overflow `i += step` into an infinite loop
    assert_eq!(
        render("{{ [1, 2, 3][0:3:9223372036854775807] | join(',') }}"),
        "1"
    );
    assert_eq!(
        render("{{ [1, 2, 3][2:0:-9223372036854775808] | join(',') }}"),
        "3"
    );
}

#[test]
fn deeply_nested_and_malformed_templates_are_rejected_at_parse_time() {
    // Issue #482 PoC #3: deeply nested parentheses
    let deep_parens = format!("{{{{ {}1{} }}}}", "(".repeat(5000), ")".repeat(5000));
    assert!(Template::new(&deep_parens, &Default::default()).is_err());

    // Other recursive / chained AST depth vectors
    let deep_lists = format!("{{{{ {}1{} }}}}", "[".repeat(500), "]".repeat(500));
    let deep_dicts = format!("{{{{ {}1{} }}}}", "{'a':".repeat(500), "}".repeat(500));
    let deep_ifs = format!(
        "{}ok{}",
        "{% if true %}".repeat(500),
        "{% endif %}".repeat(500)
    );
    let deep_elifs = format!(
        "{{% if false %}}0{}1{{% endif %}}",
        "{% elif false %}0".repeat(500)
    );
    let deep_not = format!("{{{{ {}true }}}}", "not ".repeat(500));
    let deep_ternary = format!("{{{{ {}1 }}}}", "0 if false else ".repeat(500));
    let deep_add = format!("{{{{ 1{} }}}}", " + 1".repeat(5000));
    let deep_calls = format!("{{{{ f{} }}}}", "()".repeat(500));
    let deep_members = format!("{{{{ a{} }}}}", ".b".repeat(500));

    for payload in [
        deep_lists,
        deep_dicts,
        deep_ifs,
        deep_elifs,
        deep_not,
        deep_ternary,
        deep_add,
        deep_calls,
        deep_members,
    ] {
        assert!(
            Template::new(&payload, &Default::default()).is_err(),
            "expected parse rejection for payload of len {}",
            payload.len()
        );
    }

    // Malformed AST constructs must return errors instead of aborting on debug assertions
    for malformed in [
        "{% for 1 in [1] %}{% endfor %}",
        "{% macro 1() %}{% endmacro %}",
        "{{ 1 | 2 }}",
        "{{ 1 is 2 }}",
        "{{ f(1 = 2) }}",
        "{{ 1 | f().x }}",
        "{% filter 1 %}{% endfilter %}",
        "{{ 'unterminated",
        "{# unterminated comment",
        "{{ } }}",
    ] {
        assert!(
            Template::new(malformed, &Default::default()).is_err(),
            "expected error for malformed template: {malformed}"
        );
    }
}

#[test]
fn cyclic_values_and_runtime_recursion_return_errors_cleanly() {
    // Issue #482 PoC #2: cyclic list rendered via gather_string_parts_recursive
    assert!(try_render("{% set a = [1] %}{% do a.append(a) %}{{ a }}").is_err());
    // Cyclic list/dict serialized via tojson / string / str (also exercises mark_used in caps_get)
    assert!(try_render("{% set a = [1] %}{% do a.append(a) %}{{ a | tojson }}").is_err());
    assert!(try_render("{% set a = [1] %}{% do a.append(a) %}{{ a | string }}").is_err());
    assert!(try_render("{% set a = [1] %}{% do a.append(a) %}{{ str(a) }}").is_err());
    assert!(try_render("{% set d = {} %}{% set d.self = d %}{{ d | tojson }}").is_err());
    assert!(try_render("{% set d = {} %}{% set d.self = d %}{{ d | string }}").is_err());
    assert!(try_render("{% set d = {} %}{% set d.self = d %}{{ str(d) }}").is_err());

    // Self-recursive macro and mutual recursion through {% call %} / caller()
    assert!(try_render("{% macro f() %}{{ f() }}{% endmacro %}{{ f() }}").is_err());
    assert!(try_render(
        "{% macro a() %}{{ caller() }}{% endmacro %}\
         {% macro b() %}{% call a() %}{{ b() }}{% endcall %}{% endmacro %}\
         {{ b() }}"
    )
    .is_err());

    // Deeply nested non-cyclic tuple constructed iteratively via namespace:
    // serialization fails cleanly and dropping the deep value chain does not overflow the stack.
    assert!(try_render(
        "{% set ns = namespace(t=(1, 0)) %}\
         {% for i in range(400) %}{% set ns.t = (ns.t, 0) %}{% endfor %}\
         {{ ns.t | tojson }}"
    )
    .is_err());
    assert!(try_render(
        "{% set ns = namespace(t=(1, 0)) %}\
         {% for i in range(400) %}{% set ns.t = (ns.t, 0) %}{% endfor %}\
         {{ ns.t }}"
    )
    .is_err());
    assert_eq!(
        render(
            "{% set ns = namespace(t=(1, 0)) %}\
             {% for i in range(400) %}{% set ns.t = (ns.t, 0) %}{% endfor %}\
             {{ ns.t == ns.t }}"
        ),
        "False"
    );

    // Deeply nested JSON passed to from_json must be rejected before nlohmann builds a deep tree
    assert!(try_render("{{ ('[' * 5000 + ']' * 5000) | from_json }}").is_err());

    // Mutating probe inputs during caps_get inspection must not crash
    assert!(Template::new("{% do messages.clear() %}", &Default::default()).is_err());
}

#[test]
fn memory_and_cpu_exhaustion_payloads_are_bounded() {
    // Issue #482 PoC #4: tojson with huge indent (32-bit overflow / multi-GB allocation)
    assert!(try_render("{{ [[1]] | tojson(indent=2000000000) }}").is_err());
    // Issue #482 item 4: huge range allocation
    assert!(try_render("{{ range(0, 50000000) }}").is_err());

    // Huge string repetition & exponential doubling
    assert!(try_render("{{ 'a' * 1000000000 }}").is_err());
    assert_eq!(render("{{ '' * 9000000000000 }}"), "");
    assert!(try_render(
        "{% set ns = namespace(s='a') %}\
         {% for i in range(40) %}{% set ns.s = ns.s + ns.s %}{% endfor %}\
         {{ ns.s }}"
    )
    .is_err());

    // Exponential array doubling
    assert!(try_render(
        "{% set ns = namespace(a=[1]) %}\
         {% for i in range(40) %}{% set ns.a = ns.a + ns.a %}{% endfor %}\
         {{ ns.a | length }}"
    )
    .is_err());

    // indent filter with huge or negative width
    assert!(try_render("{{ 'a' | indent(2000000000) }}").is_err());
    assert_eq!(render("{{ 'a' | indent(-5, first=true) }}"), "a");

    // Quadratic replace expansion
    assert!(try_render("{{ ('a' * 10000) | replace('a', 'b' * 10000) }}").is_err());

    // Nested loop CPU exhaustion hits step budget
    assert!(try_render(
        "{% for i in range(5000) %}{% for j in range(5000) %}{% endfor %}{% endfor %}"
    )
    .is_err());
}

fn long_tool_call_request(calls: usize) -> magnitude_templates::Request {
    let mut messages = vec![serde_json::json!({
        "role": "user",
        "content": "Run a sequence of diagnostic shell commands."
    })];
    for i in 1..=calls {
        let tc_id = format!("call_bash_{i:04}");
        messages.push(serde_json::json!({
            "role": "assistant",
            "content": null,
            "tool_calls": [{
                "id": tc_id,
                "type": "function",
                "function": {
                    "name": "bash",
                    "arguments": serde_json::json!({
                        "command": format!("echo step_{i}"),
                        "cwd": "/tmp"
                    }).to_string()
                }
            }]
        }));
        messages.push(serde_json::json!({
            "role": "tool",
            "tool_call_id": tc_id,
            "content": format!("step_{i}\n")
        }));
    }
    let mut req = magnitude_templates::Request::new(messages, 946684800);
    req.tools = vec![serde_json::json!({
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Execute a shell command",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "cwd": {"type": "string"}
                },
                "required": ["command"]
            }
        }
    })];
    req
}

#[test]
fn long_tool_call_histories_render_without_hitting_step_limit() {
    let special: magnitude_templates::SpecialTokens = [("bos_token", "<s>"), ("eos_token", "</s>")]
        .map(|(k, v)| (k.to_owned(), v.to_owned()))
        .into();

    // Muse-Glimmer-1.5 scans all messages and tool_calls per unnamed tool response (O(N^2)):
    // verify 200, 400, and 600 sequential tool calls render cleanly.
    let muse = Template::new(include_str!("assets/Muse-Glimmer-1.5-30B.jinja"), &special).unwrap();
    for calls in [200, 400, 600] {
        let req = long_tool_call_request(calls);
        let prepared = muse
            .prepare(&req)
            .unwrap_or_else(|e| panic!("Muse-Glimmer-1.5 failed at {calls} tool calls: {e}"));
        assert!(
            prepared.description().prompt.contains(&format!("step_{calls}")),
            "rendered prompt missing final tool result at {calls} calls"
        );
    }

    // Other templates with quadratic message scans (Inkling 2, DeepSeek V3.2, Gemma 4)
    // must also handle long tool-call transcripts cleanly.
    let req_250 = long_tool_call_request(250);
    for (name, source) in [
        ("Inkling-2-Mini", include_str!("assets/Inkling-2-Mini.jinja")),
        ("DeepSeek-V3.2", include_str!("assets/DeepSeek-V3.2.jinja")),
        ("Gemma-4", include_str!("assets/gemma-4-12B-it.jinja")),
    ] {
        let tmpl = Template::new(source, &special).unwrap();
        let prepared = tmpl
            .prepare(&req_250)
            .unwrap_or_else(|e| panic!("{name} failed at 250 tool calls: {e}"));
        assert!(
            prepared.description().prompt.contains("step_250"),
            "{name} prompt missing final tool result"
        );
    }
}

#[test]
fn runaway_loops_still_hit_step_ceiling_even_with_large_inputs() {
    let tmpl = Template::new(
        "{% for i in range(5000) %}{% for j in range(5000) %}{% endfor %}{% endfor %}",
        &Default::default(),
    )
    .unwrap();

    // Small/empty context trips at the base 2M step limit.
    let err_small = tmpl.render(&Default::default(), 0).unwrap_err();
    assert!(
        err_small.message.contains("step limit (2000000)"),
        "unexpected error for empty context: {}",
        err_small.message
    );

    // Large context scales up to the 100M hard ceiling, still terminating cleanly.
    let mut big_ctx = serde_json::Map::new();
    big_ctx.insert(
        "messages".into(),
        serde_json::Value::Array(
            (0..2000)
                .map(|i| serde_json::json!({"role": "user", "content": format!("m{i}")}))
                .collect(),
        ),
    );
    let err_big = tmpl.render(&big_ctx, 0).unwrap_err();
    assert!(
        err_big.message.contains("step limit (100000000)"),
        "unexpected error for large context: {}",
        err_big.message
    );
}

#[test]
fn loop_scope_and_lazy_loop_variable_preserve_jinja_semantics() {
    // Nested loops preserve outer loop metadata and loop variables after inner loops exit,
    // including when an inner loop shadows `loop` or rebinds an outer variable.
    assert_eq!(
        render(
            "{% set x = 'outer' %}\
             {% for x in [1, 2] %}\
               {{ loop.index }}:{{ x }}[\
               {% for loop in ['a', 'b'] %}{{ loop }}{% endfor %}|\
               {% for x in [9] %}{{ loop.first }}:{{ x }}{% endfor %}\
               ]:{{ loop.last }}:{{ x }};\
             {% endfor %}\
             after={{ x }}"
        ),
        "1:1[ab|True:9]:False:1;2:2[ab|True:9]:True:2;after=outer"
    );

    // Shadowing `loop` with `{% set loop = ... %}` only affects the current iteration.
    assert_eq!(
        render(
            "{% for x in [1, 2] %}\
               {% if x == 1 %}{% set loop = 'custom' %}{{ loop }}{% else %}{{ loop.index }}{% endif %},\
             {% endfor %}"
        ),
        "custom,2,"
    );

    // Macros and `{% call %}` blocks see the active loop object when invoked inside a loop.
    assert_eq!(
        render(
            "{% macro show() %}{{ loop.index }}/{{ loop.length }}{% endmacro %}\
             {% macro wrap() %}[{{ caller() }}]{% endmacro %}\
             {% for x in ['a', 'b'] %}{{ show() }}{% call wrap() %}{{ loop.index0 }}{% endcall %};{% endfor %}"
        ),
        "1/2[0];2/2[1];"
    );
}
