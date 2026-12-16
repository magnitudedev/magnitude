//! Admitted JSON Schemas: the one authority for whether a schema is valid and
//! whether a value satisfies it. Constraint grammars approximate these schemas
//! from inside; this decides.
use super::ChatError;
use serde_json::{Map, Value};
use std::sync::Arc;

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
        let mut document = source.clone();
        visit_schema_objects(&mut document, &mut |schema| {
            if let Some(Value::String(pattern)) = schema.get_mut("pattern") {
                normalize_nul_escape(pattern);
            }
        });
        if let Some(Value::String(dialect)) = source.get("$schema") {
            if jsonschema::Draft::from_schema_uri(dialect) == jsonschema::Draft::Unknown {
                document.remove("$schema");
            }
        }
        let validator = jsonschema::options()
            .should_validate_formats(false)
            .build(&Value::Object(document))
            .map_err(|error| {
                ChatError::InvalidRequest(format!(
                    "invalid JSON schema at {}: {error}",
                    pointer(&error.schema_path().to_string())
                ))
            })?;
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
    "contains",
    "not",
    "if",
    "then",
    "else",
    "propertyNames",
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
];

const SCHEMA_ARRAY_KEYWORDS: &[&str] = &["allOf", "anyOf", "oneOf", "prefixItems"];

const SUBSCHEMA_KEYWORDS: &[&str] = &[
    "items",
    "additionalProperties",
    "additionalItems",
    "contains",
    "not",
    "if",
    "then",
    "else",
    "propertyNames",
];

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

fn normalize_nul_escape(pattern: &mut String) {
    // The validator accepts the hexadecimal spelling of the ECMA-262 NUL
    // escape. Consume escaped pairs so a literal backslash stays literal.
    let mut bytes = pattern.bytes().enumerate().peekable();
    let mut normalized = String::new();
    let mut start = 0;
    while let Some((index, byte)) = bytes.next() {
        if byte == b'\\'
            && matches!(bytes.next(), Some((_, b'0')))
            && !bytes.peek().is_some_and(|(_, next)| next.is_ascii_digit())
        {
            normalized.push_str(&pattern[start..index]);
            normalized.push_str(r"\x00");
            start = index + 2;
        }
    }
    if start != 0 {
        normalized.push_str(&pattern[start..]);
        *pattern = normalized;
    }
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
                "literal": {"type": "string", "pattern": r"^\\0$"}
            }
        });
        let schema = admit(document.clone()).unwrap();
        assert_eq!(schema.source(), document.as_object().unwrap());
        assert!(schema
            .violations(&json!({"file_paths": ["abc"], "name": "abc", "literal": r"\0"}))
            .is_empty());

        let violations = schema.violations(&json!({
            "file_paths": ["a\u{0000}b"], "name": "..", "literal": "\u{0000}"
        }));
        for path in ["#/file_paths/0: ", "#/name: ", "#/literal: "] {
            assert!(
                violations.iter().any(|v| v.starts_with(path)),
                "{violations:?}"
            );
        }
        assert!(admit(json!({"type": "string", "pattern": r"\01"})).is_err());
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
}
