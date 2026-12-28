//! Admitted JSON Schemas: the one authority for whether a schema is valid and
//! whether a value satisfies it. Constraint grammars approximate these schemas
//! from inside; this decides.
use super::ChatError;
use serde_json::{Map, Value};
use std::fmt::Write as _;
use std::sync::{Arc, OnceLock};

/// A JSON Schema valid under its draft, with every reference resolvable within
/// the document. The draft is the one `$schema` names; a document naming none,
/// or a dialect this does not know, is read as 2020-12. Formats are
/// annotations, as JSON Schema 2019-09 and later define them.
#[derive(Clone)]
pub struct JsonSchema {
    source: Map<String, Value>,
    validator: Arc<jsonschema::Validator>,
}

impl JsonSchema {
    /// Admits a schema. The only failure is a schema that is not a valid JSON
    /// Schema or names a resource outside itself.
    pub fn new(mut source: Map<String, Value>) -> Result<Self, ChatError> {
        visit_schema_objects(&mut source, &mut |schema| {
            schema.retain(|key, value| {
                !(value.is_null() && NON_NULLABLE_SCHEMA_KEYWORDS.contains(&key.as_str()))
            });
        });
        let mut document = Value::Object(source.clone());
        if let Value::Object(root) = &mut document {
            if let Some(Value::String(dialect)) = source.get("$schema") {
                if jsonschema::Draft::from_schema_uri(dialect) == jsonschema::Draft::Unknown {
                    root.remove("$schema");
                }
            }
            visit_schema_objects(root, &mut normalize_ecma_patterns);
        }
        let validator = match build_validator(&document) {
            Ok(validator) => validator,
            Err(error) => {
                let relaxed = match &mut document {
                    Value::Object(root) => relax_uncompilable_ecma_patterns(&source, root),
                    _ => false,
                };
                if relaxed {
                    build_validator(&document)?
                } else {
                    return Err(error);
                }
            }
        };
        Ok(Self {
            source,
            validator: Arc::new(validator),
        })
    }

    pub fn source(&self) -> &Map<String, Value> {
        &self.source
    }

    /// Every way `value` fails the schema, each as its location and reason;
    /// empty when it conforms.
    pub fn violations(&self, value: &Value) -> Vec<String> {
        self.validator
            .iter_errors(value)
            .map(|error| format!("{}: {error}", pointer(&error.instance_path().to_string())))
            .collect()
    }
}

/// JSON Schema keywords whose valid values are never `null`. Typed clients
/// (notably Go SDKs serializing nil slices/maps without `omitempty`) emit
/// `"required": null` or `"properties": null` to mean absent; stripping those
/// before admission keeps validation, templates, and grammars consistent
/// without touching value-bearing keywords like `default`, `const`, or `enum`
/// elements.
const NON_NULLABLE_SCHEMA_KEYWORDS: &[&str] = &[
    "required",
    "properties",
    "patternProperties",
    "dependentRequired",
    "dependentSchemas",
    "$defs",
    "definitions",
    "allOf",
    "anyOf",
    "oneOf",
    "prefixItems",
    "items",
    "additionalProperties",
    "additionalItems",
    "unevaluatedProperties",
    "unevaluatedItems",
    "contains",
    "not",
    "if",
    "then",
    "else",
    "propertyNames",
    "contentSchema",
    "enum",
    "type",
    "description",
    "title",
    "format",
];

const SCHEMA_MAP_KEYWORDS: &[&str] = &[
    "properties",
    "patternProperties",
    "$defs",
    "definitions",
    "dependentSchemas",
    "dependencies",
];

const SCHEMA_ARRAY_KEYWORDS: &[&str] = &["allOf", "anyOf", "oneOf", "prefixItems"];

const SUBSCHEMA_KEYWORDS: &[&str] = &[
    "items",
    "additionalProperties",
    "additionalItems",
    "unevaluatedProperties",
    "unevaluatedItems",
    "contains",
    "not",
    "if",
    "then",
    "else",
    "propertyNames",
    "contentSchema",
];

fn build_validator(document: &Value) -> Result<jsonschema::Validator, ChatError> {
    jsonschema::options()
        .should_validate_formats(false)
        .build(document)
        .map_err(|error| {
            ChatError::InvalidRequest(format!(
                "invalid JSON schema at {}: {error}",
                pointer(&error.schema_path().to_string())
            ))
        })
}

fn visit_schema_objects(
    schema: &mut Map<String, Value>,
    visit: &mut impl FnMut(&mut Map<String, Value>),
) {
    visit(schema);
    for &key in SCHEMA_MAP_KEYWORDS {
        if let Some(Value::Object(entries)) = schema.get_mut(key) {
            for subschema in entries.values_mut() {
                if let Value::Object(map) = subschema {
                    visit_schema_objects(map, visit);
                }
            }
        }
    }
    for &key in SCHEMA_ARRAY_KEYWORDS {
        if let Some(Value::Array(items)) = schema.get_mut(key) {
            for item in items {
                if let Value::Object(map) = item {
                    visit_schema_objects(map, visit);
                }
            }
        }
    }
    for &key in SUBSCHEMA_KEYWORDS {
        match schema.get_mut(key) {
            Some(Value::Object(map)) => visit_schema_objects(map, visit),
            Some(Value::Array(items)) if key == "items" => {
                for item in items {
                    if let Value::Object(map) = item {
                        visit_schema_objects(map, visit);
                    }
                }
            }
            _ => {}
        }
    }
}

fn normalize_ecma_patterns(schema: &mut Map<String, Value>) {
    if let Some(Value::String(pattern)) = schema.get_mut("pattern") {
        let normalized = normalize_ecma_pattern(pattern);
        if normalized != *pattern {
            *pattern = normalized;
        }
    }
    if let Some(Value::Object(entries)) = schema.get_mut("patternProperties") {
        let needs_rewrite = entries
            .keys()
            .any(|key| normalize_ecma_pattern(key) != *key);
        if needs_rewrite {
            let old = std::mem::take(entries);
            for (key, subschema) in old {
                let normalized = normalize_ecma_pattern(&key);
                match entries.remove(&normalized) {
                    None => {
                        entries.insert(normalized, subschema);
                    }
                    Some(existing) => {
                        let mut combined = Map::new();
                        combined.insert(
                            "allOf".to_owned(),
                            Value::Array(vec![existing, subschema]),
                        );
                        entries.insert(normalized, Value::Object(combined));
                    }
                }
            }
        }
    }
}

/// Translates ECMA-262 regex constructs that `jsonschema`'s Rust regex
/// translator (`jsonschema-regex` / `fancy-regex`) rejects into semantically
/// equivalent Rust regex syntax:
/// - `\0` (not followed by an ASCII digit) -> `\x00`
/// - `\b` inside `[...]` -> `\x08`
/// - `\cA`..`\cZ` / `\ca`..`\cz` -> `\xHH` (works even alongside lookarounds)
/// - UTF-16 surrogate pairs `\uD800..\uDBFF` + `\uDC00..\uDFFF` -> `\u{XXXXX}`
/// - Empty character classes `[]` -> `[^\x00-\u{10FFFF}]`, `[^]` -> `[\x00-\u{10FFFF}]`
/// - Inside `[...]`: literal `[` -> `\[`, `&` -> `\&`, `~` -> `\~`, and non-range
///   `-` -> `\-` so `regex-syntax` never treats ECMA-262 classes as nested classes
///   or `--`/`&&`/`~~` set operators.
fn normalize_ecma_pattern(pattern: &str) -> String {
    let bytes = pattern.as_bytes();
    let len = bytes.len();
    let mut out = String::with_capacity(len);
    let mut i = 0;

    while i < len {
        match bytes[i] {
            b'\\' => {
                i = copy_ecma_escape(pattern, i, false, &mut out);
            }
            b'[' => {
                i = copy_ecma_class(pattern, i, &mut out);
            }
            _ => {
                let ch = pattern[i..].chars().next().expect("i < len");
                out.push(ch);
                i += ch.len_utf8();
            }
        }
    }
    out
}

fn parse_hex4(bytes: &[u8]) -> Option<u32> {
    if bytes.len() < 4 {
        return None;
    }
    let mut value = 0u32;
    for &b in &bytes[..4] {
        let digit = match b {
            b'0'..=b'9' => (b - b'0') as u32,
            b'a'..=b'f' => (b - b'a' + 10) as u32,
            b'A'..=b'F' => (b - b'A' + 10) as u32,
            _ => return None,
        };
        value = (value << 4) | digit;
    }
    Some(value)
}

fn parse_surrogate_pair(pattern: &str, i: usize) -> Option<(u32, usize)> {
    let bytes = pattern.as_bytes();
    if i + 12 > bytes.len() {
        return None;
    }
    let high = parse_hex4(&bytes[i + 2..i + 6])?;
    if !(0xD800..=0xDBFF).contains(&high) {
        return None;
    }
    if &bytes[i + 6..i + 8] != b"\\u" {
        return None;
    }
    let low = parse_hex4(&bytes[i + 8..i + 12])?;
    if !(0xDC00..=0xDFFF).contains(&low) {
        return None;
    }
    let scalar = 0x10000 + ((high - 0xD800) << 10) + (low - 0xDC00);
    Some((scalar, i + 12))
}

fn copy_ecma_escape(pattern: &str, i: usize, in_class: bool, out: &mut String) -> usize {
    let bytes = pattern.as_bytes();
    if i + 1 >= bytes.len() {
        out.push('\\');
        return bytes.len();
    }
    match bytes[i + 1] {
        // ECMA-262 NUL escape: `\0` not followed by an ASCII decimal digit.
        b'0' if !bytes.get(i + 2).is_some_and(u8::is_ascii_digit) => {
            out.push_str(r"\x00");
            i + 2
        }
        // ECMA-262 backspace escape inside a character class.
        b'b' if in_class => {
            out.push_str(r"\x08");
            i + 2
        }
        // ECMA-262 control escape `\cA`..`\cZ` / `\ca`..`\cz`.
        b'c' if bytes.get(i + 2).is_some_and(u8::is_ascii_alphabetic) => {
            let control = bytes[i + 2] % 32;
            let _ = write!(out, "\\x{control:02x}");
            i + 3
        }
        // `\xHH`
        b'x' if i + 4 <= bytes.len()
            && bytes[i + 2].is_ascii_hexdigit()
            && bytes[i + 3].is_ascii_hexdigit() =>
        {
            out.push_str(&pattern[i..i + 4]);
            i + 4
        }
        // `\u{...}`, UTF-16 surrogate pair `\uD800..\uDBFF\uDC00..\uDFFF`, or `\uHHHH`.
        b'u' => {
            if let Some((scalar, next)) = parse_surrogate_pair(pattern, i) {
                let _ = write!(out, "\\u{{{scalar:x}}}");
                return next;
            }
            if bytes.get(i + 2) == Some(&b'{') {
                if let Some(rel_end) = pattern[i + 3..].find('}') {
                    let end = i + 3 + rel_end + 1;
                    out.push_str(&pattern[i..end]);
                    return end;
                }
            }
            if i + 6 <= bytes.len() && bytes[i + 2..i + 6].iter().all(u8::is_ascii_hexdigit) {
                out.push_str(&pattern[i..i + 6]);
                return i + 6;
            }
            out.push_str(r"\u");
            i + 2
        }
        // `\p{...}` / `\P{...}`
        b'p' | b'P' if bytes.get(i + 2) == Some(&b'{') => {
            if let Some(rel_end) = pattern[i + 3..].find('}') {
                let end = i + 3 + rel_end + 1;
                out.push_str(&pattern[i..end]);
                return end;
            }
            out.push_str(&pattern[i..i + 2]);
            i + 2
        }
        _ => {
            let escaped = pattern[i + 1..].chars().next().expect("i + 1 < len");
            out.push('\\');
            out.push(escaped);
            i + 1 + escaped.len_utf8()
        }
    }
}

fn copy_class_atom(pattern: &str, i: usize, out: &mut String) -> usize {
    let bytes = pattern.as_bytes();
    match bytes[i] {
        b'\\' => copy_ecma_escape(pattern, i, true, out),
        b'-' => {
            out.push_str(r"\-");
            i + 1
        }
        b'[' => {
            out.push_str(r"\[");
            i + 1
        }
        b'&' => {
            out.push_str(r"\&");
            i + 1
        }
        b'~' => {
            out.push_str(r"\~");
            i + 1
        }
        _ => {
            let ch = pattern[i..].chars().next().expect("i < len");
            out.push(ch);
            i + ch.len_utf8()
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RangeStart {
    None,
    Single,
    ClassEscape,
}

fn is_class_shorthand_escape(pattern: &str, i: usize) -> bool {
    let bytes = pattern.as_bytes();
    bytes.get(i) == Some(&b'\\')
        && matches!(
            bytes.get(i + 1),
            Some(b'd' | b'D' | b'w' | b'W' | b's' | b'S')
        )
}

fn copy_ecma_class(pattern: &str, start: usize, out: &mut String) -> usize {
    let bytes = pattern.as_bytes();
    let len = bytes.len();
    if bytes.get(start + 1) == Some(&b']') {
        out.push_str(r"[^\x00-\u{10FFFF}]");
        return start + 2;
    }
    if bytes.get(start + 1) == Some(&b'^') && bytes.get(start + 2) == Some(&b']') {
        out.push_str(r"[\x00-\u{10FFFF}]");
        return start + 3;
    }
    out.push('[');
    let mut i = start + 1;
    if i < len && bytes[i] == b'^' {
        out.push('^');
        i += 1;
    }
    let mut range_start = RangeStart::None;
    while i < len {
        match bytes[i] {
            b']' => {
                out.push(']');
                return i + 1;
            }
            b'\\' => {
                let is_shorthand = is_class_shorthand_escape(pattern, i);
                i = copy_ecma_escape(pattern, i, true, out);
                range_start = if is_shorthand {
                    RangeStart::ClassEscape
                } else {
                    RangeStart::Single
                };
            }
            b'-' => {
                if range_start != RangeStart::None && i + 1 < len && bytes[i + 1] != b']' {
                    // ECMA-262 Annex B CharacterRangeOrUnion: when either operand of
                    // `ClassAtom - ClassAtom` is a character class escape, the `-` is a literal
                    // hyphen in the union rather than a range, while still consuming both atoms.
                    if range_start == RangeStart::ClassEscape
                        || is_class_shorthand_escape(pattern, i + 1)
                    {
                        out.push_str(r"\-");
                    } else {
                        out.push('-');
                    }
                    i += 1;
                    i = copy_class_atom(pattern, i, out);
                    range_start = RangeStart::None;
                } else {
                    out.push_str(r"\-");
                    i += 1;
                    range_start = RangeStart::Single;
                }
            }
            b'[' => {
                out.push_str(r"\[");
                i += 1;
                range_start = RangeStart::Single;
            }
            b'&' => {
                out.push_str(r"\&");
                i += 1;
                range_start = RangeStart::Single;
            }
            b'~' => {
                out.push_str(r"\~");
                i += 1;
                range_start = RangeStart::Single;
            }
            _ => {
                let ch = pattern[i..].chars().next().expect("i < len");
                out.push(ch);
                i += ch.len_utf8();
                range_start = RangeStart::Single;
            }
        }
    }
    i
}

fn pattern_compiles(pattern: &str) -> bool {
    let mut schema = Map::new();
    schema.insert("pattern".to_owned(), Value::String(pattern.to_owned()));
    jsonschema::options()
        .should_validate_formats(false)
        .build(&Value::Object(schema))
        .is_ok()
}

fn is_valid_ecma_regex(pattern: &str) -> bool {
    static VALIDATOR: OnceLock<jsonschema::Validator> = OnceLock::new();
    let validator = VALIDATOR.get_or_init(|| {
        let mut schema = Map::new();
        schema.insert("type".to_owned(), Value::String("string".to_owned()));
        schema.insert("format".to_owned(), Value::String("regex".to_owned()));
        jsonschema::options()
            .should_validate_formats(true)
            .build(&Value::Object(schema))
            .expect("static regex format schema is valid")
    });
    validator.is_valid(&Value::String(pattern.to_owned()))
}

/// Drops `pattern` and `patternProperties` entries from the validator copy
/// ONLY when they are valid ECMA-262 regexes that `fancy-regex` cannot compile
/// (e.g. ES2018 variable-length lookbehind or ES2025 duplicate named groups).
/// Genuinely invalid patterns stay intact so schema admission still rejects them.
fn relax_uncompilable_ecma_patterns(
    original: &Map<String, Value>,
    target: &mut Map<String, Value>,
) -> bool {
    let mut changed = false;

    for &key in SCHEMA_MAP_KEYWORDS {
        if let (Some(Value::Object(orig_entries)), Some(Value::Object(target_entries))) =
            (original.get(key), target.get_mut(key))
        {
            for (entry_key, orig_sub) in orig_entries {
                if let Value::Object(orig_map) = orig_sub {
                    let target_key = if key == "patternProperties" {
                        normalize_ecma_pattern(entry_key)
                    } else {
                        entry_key.clone()
                    };
                    if let Some(Value::Object(target_map)) = target_entries.get_mut(&target_key) {
                        if relax_uncompilable_ecma_patterns(orig_map, target_map) {
                            changed = true;
                        }
                    }
                }
            }
        }
    }
    for &key in SCHEMA_ARRAY_KEYWORDS {
        if let (Some(Value::Array(orig_items)), Some(Value::Array(target_items))) =
            (original.get(key), target.get_mut(key))
        {
            for (orig_item, target_item) in orig_items.iter().zip(target_items.iter_mut()) {
                if let (Value::Object(orig_map), Value::Object(target_map)) =
                    (orig_item, target_item)
                {
                    if relax_uncompilable_ecma_patterns(orig_map, target_map) {
                        changed = true;
                    }
                }
            }
        }
    }
    for &key in SUBSCHEMA_KEYWORDS {
        match (original.get(key), target.get_mut(key)) {
            (Some(Value::Object(orig_map)), Some(Value::Object(target_map))) => {
                if relax_uncompilable_ecma_patterns(orig_map, target_map) {
                    changed = true;
                }
            }
            (Some(Value::Array(orig_items)), Some(Value::Array(target_items)))
                if key == "items" =>
            {
                for (orig_item, target_item) in orig_items.iter().zip(target_items.iter_mut()) {
                    if let (Value::Object(orig_map), Value::Object(target_map)) =
                        (orig_item, target_item)
                    {
                        if relax_uncompilable_ecma_patterns(orig_map, target_map) {
                            changed = true;
                        }
                    }
                }
            }
            _ => {}
        }
    }

    let mut drop_pattern = false;
    if let (Some(Value::String(orig_pattern)), Some(Value::String(norm_pattern))) =
        (original.get("pattern"), target.get("pattern"))
    {
        if !pattern_compiles(norm_pattern) && is_valid_ecma_regex(orig_pattern) {
            drop_pattern = true;
        }
    }
    if drop_pattern {
        target.remove("pattern");
        changed = true;
    }

    let mut dropped_pattern_properties = false;
    if let (Some(Value::Object(orig_entries)), Some(Value::Object(target_entries))) = (
        original.get("patternProperties"),
        target.get_mut("patternProperties"),
    ) {
        let mut to_remove = Vec::new();
        for orig_key in orig_entries.keys() {
            let norm_key = normalize_ecma_pattern(orig_key);
            if target_entries.contains_key(&norm_key)
                && !pattern_compiles(&norm_key)
                && is_valid_ecma_regex(orig_key)
            {
                to_remove.push(norm_key);
            }
        }
        if !to_remove.is_empty() {
            for key in to_remove {
                target_entries.remove(&key);
            }
            dropped_pattern_properties = true;
            changed = true;
        }
    }
    if dropped_pattern_properties
        && target
            .get("additionalProperties")
            .is_some_and(|value| *value != Value::Bool(true))
    {
        target.remove("additionalProperties");
    }

    changed
}

fn pointer(location: &str) -> String {
    format!("#{location}")
}

impl PartialEq for JsonSchema {
    fn eq(&self, other: &Self) -> bool {
        self.source == other.source
    }
}

impl std::fmt::Debug for JsonSchema {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_tuple("JsonSchema")
            .field(&self.source)
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn admit(schema: Value) -> Result<JsonSchema, ChatError> {
        let Value::Object(source) = schema else {
            panic!("schema fixtures are objects")
        };
        JsonSchema::new(source)
    }

    #[test]
    fn only_invalid_schemas_are_rejected() {
        for valid in [
            json!({}),
            json!({"type": "number", "exclusiveMinimum": 0}),
            json!({"$schema": "http://json-schema.org/draft-04/schema#", "type": "integer", "minimum": 0, "exclusiveMinimum": true}),
            json!({"not": {}, "if": true, "then": false, "uniqueItems": true, "x-vendor": [1]}),
            json!({"$defs": {"a": {"$anchor": "foo"}}, "properties": {"x": {"$ref": "#foo"}}}),
            json!({"format": "not-a-known-format"}),
            json!({"$schema": "http://json-schema.org/draft-06/schema#", "type": "string"}),
            json!({"$schema": "https://spec.openapis.org/oas/3.1/dialect/base", "type": "string"}),
            json!({"$schema": "urn:example:custom", "type": "string"}),
        ] {
            assert!(admit(valid.clone()).is_ok(), "{valid}");
        }
        for invalid in [
            json!({"type": "integr"}),
            json!({"minimum": "0"}),
            json!({"required": "a"}),
            json!({"$ref": "#/$defs/missing"}),
            json!({"$ref": "https://example.com/schema.json"}),
            json!({"$schema": "http://json-schema.org/draft-04/schema#", "exclusiveMinimum": 0}),
        ] {
            let error = admit(invalid.clone()).expect_err(&invalid.to_string());
            assert!(matches!(error, ChatError::InvalidRequest(_)), "{invalid}");
        }
    }

    #[test]
    fn violations_locate_each_failure() {
        let schema = admit(json!({
            "type": "object",
            "properties": {"timeout": {"type": "number", "exclusiveMinimum": 0}, "email": {"format": "email"}},
            "required": ["command"]
        }))
        .unwrap();
        assert!(schema
            .violations(&json!({"command": "ls", "email": "not an email"}))
            .is_empty());
        let violations = schema.violations(&json!({"timeout": 0}));
        assert_eq!(violations.len(), 2, "{violations:?}");
        assert!(
            violations.iter().any(|v| v.starts_with("#/timeout: ")),
            "{violations:?}"
        );
    }

    #[test]
    fn normalizes_go_serialized_null_schema_keywords_without_corrupting_values() {
        let schema = admit(json!({
            "type": "object",
            "properties": null,
            "required": null
        }))
        .expect("top-level null properties and required should normalize");
        assert!(schema.source().get("properties").is_none());
        assert!(schema.source().get("required").is_none());
        assert!(schema.violations(&json!({"anything": 1})).is_empty());

        let nested = admit(json!({
            "type": "object",
            "properties": {
                "required": {
                    "type": ["boolean", "null"],
                    "default": null,
                    "const": null
                },
                "filter": {
                    "type": "object",
                    "properties": null,
                    "required": null
                },
                "items": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": { "name": { "type": "string", "description": null } },
                        "required": null
                    }
                }
            },
            "$defs": {
                "empty": { "type": "object", "properties": null, "required": null }
            },
            "anyOf": [
                { "type": "object", "required": null }
            ],
            "required": ["filter"]
        }))
        .expect("nested null schema keywords should normalize");
        // Property literally named "required" and value-bearing null keywords stay intact.
        assert_eq!(nested.source()["properties"]["required"]["default"], json!(null));
        assert_eq!(nested.source()["properties"]["required"]["const"], json!(null));
        assert!(nested.source()["properties"]["filter"].get("properties").is_none());
        assert!(nested.source()["properties"]["filter"].get("required").is_none());
        assert!(nested.source()["$defs"]["empty"].get("required").is_none());
        assert!(nested.violations(&json!({"filter": {}})).is_empty());
        assert!(!nested.violations(&json!({})).is_empty());

        // A null subschema inside `properties` is genuinely invalid, not an absent keyword.
        assert!(admit(json!({"type": "object", "properties": {"broken": null}})).is_err());
    }

    #[test]
    fn ecma_patterns_are_admitted_and_enforced() {
        let document = json!({
            "type": "object",
            "properties": {
                "file_paths": {
                    "type": "array",
                    "items": {"type": "string", "pattern": r"^[^\0]*$"}
                },
                "name": {
                    "type": "string",
                    "pattern": r"^(?!\.\.?(?:\/|$))[A-Za-z0-9_\-.~:@+]{1,200}$"
                },
                "literal_backslash_zero": {"type": "string", "pattern": r"^\\0$"},
                "escaped_backslash_and_nul": {"type": "string", "pattern": r"^\\\0$"},
                "backspace_in_class": {"type": "string", "pattern": r"^[^\b]+$"},
                "any_char_empty_negated_class": {"type": "string", "pattern": r"^[^]+$"},
                "empty_class": {"type": "string", "pattern": r"^[]*$"},
                "literal_bracket_and_ops_in_class": {"type": "string", "pattern": r"^[a[b&&~~]+$"},
                "dash_range": {"type": "string", "pattern": r"^[---]+$"},
                "dash_after_range": {"type": "string", "pattern": r"^[a-z-9]+$"},
                "control_with_lookahead": {"type": "string", "pattern": r"^(?=\cA).$"},
                "surrogate_pair": {"type": "string", "pattern": r"^\uD83D\uDE00$"}
            },
            "patternProperties": {
                r"^x-[^\0]+$": {"type": "string"}
            }
        });
        let schema = admit(document.clone()).expect("valid ECMA-262 patterns must be admitted");
        assert_eq!(schema.source(), document.as_object().unwrap());

        assert!(schema
            .violations(&json!({
                "file_paths": ["src/main.rs"],
                "name": "artifact-1",
                "literal_backslash_zero": r"\0",
                "escaped_backslash_and_nul": "\\\u{0000}",
                "backspace_in_class": "ok",
                "any_char_empty_negated_class": "a\nb",
                "empty_class": "",
                "literal_bracket_and_ops_in_class": "a[b&~",
                "dash_range": "--",
                "dash_after_range": "a-9",
                "control_with_lookahead": "\u{0001}",
                "surrogate_pair": "\u{1F600}",
                "x-meta": "ok"
            }))
            .is_empty());

        let violations = schema.violations(&json!({
            "file_paths": ["a\u{0000}b"],
            "name": "..",
            "literal_backslash_zero": "\u{0000}",
            "escaped_backslash_and_nul": r"\0",
            "backspace_in_class": "a\u{0008}b",
            "empty_class": "x",
            "control_with_lookahead": "A",
            "surrogate_pair": "x",
            "x-meta": 42
        }));
        for path in [
            "#/file_paths/0: ",
            "#/name: ",
            "#/literal_backslash_zero: ",
            "#/escaped_backslash_and_nul: ",
            "#/backspace_in_class: ",
            "#/empty_class: ",
            "#/control_with_lookahead: ",
            "#/surrogate_pair: ",
            "#/x-meta: ",
        ] {
            assert!(
                violations.iter().any(|v| v.starts_with(path)),
                "missing expected violation at {path}: {violations:?}"
            );
        }

        // PatternProperties with colliding normalized keys stay enforced via allOf.
        let colliding = admit(json!({
            "type": "object",
            "patternProperties": {
                r"^\0$": {"type": "string", "minLength": 2},
                r"^\x00$": {"type": "string", "maxLength": 3}
            }
        }))
        .expect("colliding normalized patternProperties keys must admit");
        assert!(colliding.violations(&json!({"\u{0000}": "ok"})).is_empty());
        assert!(!colliding.violations(&json!({"\u{0000}": "x"})).is_empty());
        assert!(!colliding.violations(&json!({"\u{0000}": "toolong"})).is_empty());
    }

    #[test]
    fn valid_ecma_patterns_beyond_fancy_regex_admit_while_invalid_regexes_fail() {
        // Valid ECMA-262 patterns that fancy-regex cannot compile (ES2018 variable-length
        // lookbehind, ES2025 duplicate named capture groups in separate alternatives).
        for valid_schema in [
            json!({"type": "string", "pattern": r"(?<=a+)b"}),
            json!({"type": "string", "pattern": r"(?<n>a)|(?<n>b)"}),
            json!({
                "type": "object",
                "unevaluatedProperties": {"type": "string", "pattern": r"(?<=a+)b"}
            }),
            json!({
                "type": "object",
                "patternProperties": {r"(?<=a+)b": {"type": "string"}},
                "additionalProperties": false
            }),
        ] {
            let schema = admit(valid_schema.clone())
                .unwrap_or_else(|e| panic!("valid ECMA-262 schema rejected: {valid_schema}: {e}"));
            assert_eq!(schema.source(), valid_schema.as_object().unwrap());
        }

        // Genuinely invalid ECMA-262 regexes must still be rejected.
        for invalid_pattern in [r"\01", r"\00", r"[unclosed", r"(abc", r"\c1", r"a{3,2}"] {
            assert!(
                admit(json!({"type": "string", "pattern": invalid_pattern})).is_err(),
                "invalid pattern must be rejected: {invalid_pattern}"
            );
            assert!(
                admit(json!({
                    "type": "object",
                    "patternProperties": {invalid_pattern: {"type": "string"}}
                }))
                .is_err(),
                "invalid patternProperties key must be rejected: {invalid_pattern}"
            );
        }
    }

    #[test]
    fn ecma_class_shorthand_hyphens_are_normalized_and_enforced() {
        // Common ECMA-262 patterns where `-` is adjacent to a character class shorthand
        // (`\w`, `\d`, `\s`, `\S`) must compile AND enforce exact Annex B semantics.
        let cases: &[(&str, &[&str], &[&str])] = &[
            (
                r"^[\w-\.]+@([\w-]+\.)+[\w-]{2,4}$",
                &["alice.bob-1@sub-domain.example.com"],
                &["alice!bob@example.com", "not-an-email"],
            ),
            (r"^[\w-\.]+$", &["foo-bar.baz_1"], &["foo!bar", "a b"]),
            (r"^[a-\w]+$", &["a-z_9"], &["!", " "]),
            (r"^[\d-a]+$", &["0-9a"], &["b", "z"]),
            (r"^[a-\d]+$", &["a-5"], &["b", "."]),
            (r"^[0-\d]+$", &["0-5"], &["a", "."]),
            (r"^[a-z-\d]+$", &["a", "m", "z", "-", "5"], &[".", "!"]),
            (r"^[\d-\s]+$", &["5- \t"], &["a", "!"]),
            // Annex B `ClassAtom - ClassAtom` consumes both atoms even on a class-escape union:
            // `[\d-a-f]` matches digits, `-`, `a`, `f` (NOT `c`).
            (r"^[\d-a-f]+$", &["0", "-", "a", "f"], &["c", "e", "z"]),
            // `[\w--f]` parses `\w--` as union + literal `f` (NOT range `'-'..='f'`, so `.` fails).
            (r"^[\w--f]+$", &["a", "-", "f", "0"], &[".", "/", "!"]),
            // `[a-\d--0]` parses `a-\d` as union, then `--0` as range `'-'..='0'` (includes `.`, `/`).
            (r"^[a-\d--0]+$", &["a", "-", "5", ".", "/", "0"], &["!", "b"]),
            // `[a-c--\d]` parses `a-c` as range, then `--\d` as union (does NOT include `.`).
            (r"^[a-c--\d]+$", &["a", "b", "c", "-", "5"], &[".", "d"]),
        ];

        for (pattern, accepted, rejected) in cases {
            let schema = admit(json!({"type": "string", "pattern": pattern}))
                .unwrap_or_else(|e| panic!("valid ECMA-262 pattern rejected: {pattern}: {e}"));
            assert_eq!(schema.source()["pattern"], json!(pattern));
            for value in *accepted {
                let violations = schema.violations(&json!(value));
                assert!(
                    violations.is_empty(),
                    "pattern {pattern} should accept {value:?}, got {violations:?}"
                );
            }
            for value in *rejected {
                assert!(
                    !schema.violations(&json!(value)).is_empty(),
                    "pattern {pattern} must reject {value:?} (must not silently drop enforcement)"
                );
            }
        }

        // `\p{...}` / `\P{...}` next to `-` is a syntax error in both `/u` and Annex B JS and
        // must NOT be normalized into a valid pattern.
        for invalid in [r"^[\p{L}-a]+$", r"^[a-\p{L}]+$"] {
            assert!(
                admit(json!({"type": "string", "pattern": invalid})).is_err(),
                "invalid unicode property range must be rejected: {invalid}"
            );
        }

        // Also enforced in `patternProperties` (must not be dropped as uncompilable).
        let props = admit(json!({
            "type": "object",
            "patternProperties": {
                r"^[\w-\.]+$": {"type": "integer"}
            },
            "additionalProperties": false
        }))
        .expect("patternProperties with [\\w-\\.] must admit and enforce");
        assert!(props.violations(&json!({"a-b.c": 1})).is_empty());
        assert!(!props.violations(&json!({"a-b.c": "wrong"})).is_empty());
        assert!(!props.violations(&json!({"a!b": 1})).is_empty());
    }
}
