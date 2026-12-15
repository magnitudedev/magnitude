//! Seismic lexer (frozen Gate 0A lexical convention).
//!
//! Enforces strict Rust lexical rules with zero bracket overloading:
//! - `lowercase` keywords, combinators, and scalar primitives
//! - `UpperCamelCase` types and enum variants
//! - `<...>` compile-time / type parameters
//! - `[...]` indexing, slicing, and owned shaped-value array types
//! - `(...)` runtime arguments and tuples
//! - `{...}` blocks and declaration bodies

use crate::span::Span;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Token {
    pub kind: TokenKind,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum IntSuffix {
    None,
    I32,
    U32,
    U64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FloatSuffix {
    None,
    F16,
    BF16,
    F32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TokenKind {
    // Keywords (lowercase)
    KwFn,
    KwStruct,
    KwEnum,
    KwDim,
    KwConst,
    KwRepr,
    KwWhere,
    KwWitness,
    KwExact,
    KwMut,
    KwPar,
    KwFor,
    KwIn,
    KwStream,
    KwReduce,
    KwReduceByIndex,
    KwScan,
    KwContract,
    KwPublish,
    KwPruneWhen,
    KwInto,
    KwLet,
    KwIf,
    KwElse,
    KwMatch,
    KwReturn,
    KwInf,
    KwTrue,
    KwFalse,

    // Identifiers (both lowercase and UpperCamelCase; case distinction checked in parser/checker)
    Ident(String),

    // Literals
    AssetPath(String),
    IntLit(u64, IntSuffix),
    /// Raw float text preserved so exact bit conversion (`f32::from_str`) is deterministic.
    FloatLit(String, FloatSuffix),

    // Delimiters
    LParen,   // (
    RParen,   // )
    LBracket, // [
    RBracket, // ]
    LBrace,   // {
    RBrace,   // }

    // Punctuation & Operators
    Lt,         // <
    Gt,         // >
    Le,         // <=
    Ge,         // >=
    Eq,         // =
    EqEq,       // ==
    BangEq,     // !=
    Bang,       // !
    Plus,       // +
    Minus,      // -
    Star,       // *
    Slash,      // /
    Percent,    // %
    Amp,        // &
    AmpAmp,     // &&
    Pipe,       // |
    PipePipe,   // ||
    Caret,      // ^
    Shl,        // <<
    Shr,        // >>
    Comma,      // ,
    Colon,      // :
    ColonColon, // ::
    Semi,       // ;
    Dot,        // .
    DotDot,     // ..
    Arrow,      // ->
    FatArrow,   // =>
    At,         // @

    Eof,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LexError {
    pub message: String,
    pub span: Span,
}

impl std::fmt::Display for LexError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "lex error at {:?}: {}", self.span, self.message)
    }
}

impl std::error::Error for LexError {}

pub fn lex(source: &str) -> Result<Vec<Token>, LexError> {
    let bytes = source.as_bytes();
    let len = bytes.len();
    let mut pos = 0usize;
    let mut tokens = Vec::new();

    while pos < len {
        let b = bytes[pos];
        // Whitespace
        if b.is_ascii_whitespace() {
            pos += 1;
            continue;
        }
        // Line comment `// ...`
        if b == b'/' && pos + 1 < len && bytes[pos + 1] == b'/' {
            pos += 2;
            while pos < len && bytes[pos] != b'\n' {
                pos += 1;
            }
            continue;
        }
        // Block comment `/* ... */` (supports nesting)
        if b == b'/' && pos + 1 < len && bytes[pos + 1] == b'*' {
            let start = pos;
            pos += 2;
            let mut depth = 1usize;
            while pos < len && depth > 0 {
                if bytes[pos] == b'/' && pos + 1 < len && bytes[pos + 1] == b'*' {
                    depth += 1;
                    pos += 2;
                } else if bytes[pos] == b'*' && pos + 1 < len && bytes[pos + 1] == b'/' {
                    depth -= 1;
                    pos += 2;
                } else {
                    pos += 1;
                }
            }
            if depth != 0 {
                return Err(LexError {
                    message: "unterminated block comment".into(),
                    span: Span::new(start, pos),
                });
            }
            continue;
        }

        let start = pos;

        // The only quoted literal is a native source path. Use '/' on
        // every host so a saved declaration has the same meaning elsewhere.
        if b == b'"' {
            pos += 1;
            while pos < len && bytes[pos] != b'"' {
                if bytes[pos].is_ascii_control() || bytes[pos] == b'\\' {
                    return Err(LexError {
                        message: "invalid native asset path character".into(),
                        span: Span::new(start, pos + 1),
                    });
                }
                pos += 1;
            }
            if pos == len {
                return Err(LexError {
                    message: "unterminated native asset path".into(),
                    span: Span::new(start, pos),
                });
            }
            tokens.push(Token {
                kind: TokenKind::AssetPath(source[start + 1..pos].to_owned()),
                span: Span::new(start, pos + 1),
            });
            pos += 1;
            continue;
        }

        // Identifier or keyword
        if b.is_ascii_alphabetic() || b == b'_' {
            pos += 1;
            while pos < len && (bytes[pos].is_ascii_alphanumeric() || bytes[pos] == b'_') {
                pos += 1;
            }
            let text = &source[start..pos];
            let kind = match text {
                "fn" => TokenKind::KwFn,
                "struct" => TokenKind::KwStruct,
                "enum" => TokenKind::KwEnum,
                "dim" => TokenKind::KwDim,
                "const" => TokenKind::KwConst,
                "repr" => TokenKind::KwRepr,
                "where" => TokenKind::KwWhere,
                "witness" => TokenKind::KwWitness,
                "exact" => TokenKind::KwExact,
                "mut" => TokenKind::KwMut,
                "par" => TokenKind::KwPar,
                "for" => TokenKind::KwFor,
                "in" => TokenKind::KwIn,
                "stream" => TokenKind::KwStream,
                "reduce" => TokenKind::KwReduce,
                "reduce_by_index" => TokenKind::KwReduceByIndex,
                "scan" => TokenKind::KwScan,
                "contract" => TokenKind::KwContract,
                "publish" => TokenKind::KwPublish,
                "prune_when" => TokenKind::KwPruneWhen,
                "into" => TokenKind::KwInto,
                "let" => TokenKind::KwLet,
                "if" => TokenKind::KwIf,
                "else" => TokenKind::KwElse,
                "match" => TokenKind::KwMatch,
                "return" => TokenKind::KwReturn,
                "inf" => TokenKind::KwInf,
                "true" => TokenKind::KwTrue,
                "false" => TokenKind::KwFalse,
                _ => TokenKind::Ident(text.to_owned()),
            };
            tokens.push(Token {
                kind,
                span: Span::new(start, pos),
            });
            continue;
        }

        // Number literal (integer or float, with optional type suffix)
        if b.is_ascii_digit() {
            let mut is_float = false;
            // Hex literal 0x...
            if b == b'0' && pos + 1 < len && (bytes[pos + 1] == b'x' || bytes[pos + 1] == b'X') {
                pos += 2;
                let hex_start = pos;
                while pos < len && (bytes[pos].is_ascii_hexdigit() || bytes[pos] == b'_') {
                    pos += 1;
                }
                let digits: String = source[hex_start..pos]
                    .chars()
                    .filter(|c| *c != '_')
                    .collect();
                let val = u64::from_str_radix(&digits, 16).map_err(|_| LexError {
                    message: format!("invalid hex literal `{}`", &source[start..pos]),
                    span: Span::new(start, pos),
                })?;
                let suffix = lex_int_suffix(source, &mut pos)?;
                tokens.push(Token {
                    kind: TokenKind::IntLit(val, suffix),
                    span: Span::new(start, pos),
                });
                continue;
            }

            while pos < len && (bytes[pos].is_ascii_digit() || bytes[pos] == b'_') {
                pos += 1;
            }
            // Fractional part: `.` followed by digit (not `..`)
            if pos < len
                && bytes[pos] == b'.'
                && pos + 1 < len
                && bytes[pos + 1].is_ascii_digit()
            {
                is_float = true;
                pos += 1;
                while pos < len && (bytes[pos].is_ascii_digit() || bytes[pos] == b'_') {
                    pos += 1;
                }
            }
            // Exponent part: e/E[+-]?digits
            if pos < len && (bytes[pos] == b'e' || bytes[pos] == b'E') {
                is_float = true;
                pos += 1;
                if pos < len && (bytes[pos] == b'+' || bytes[pos] == b'-') {
                    pos += 1;
                }
                let exp_start = pos;
                while pos < len && (bytes[pos].is_ascii_digit() || bytes[pos] == b'_') {
                    pos += 1;
                }
                if pos == exp_start {
                    return Err(LexError {
                        message: "expected exponent digits in float literal".into(),
                        span: Span::new(start, pos),
                    });
                }
            }

            let num_end = pos;
            let raw_num: String = source[start..num_end]
                .chars()
                .filter(|c| *c != '_')
                .collect();

            // Check optional type suffix (do not consume `x<digit>` tile separators like `1x32`, `128x128`).
            let suffix_start = pos;
            let is_tile_sep = !is_float
                && pos + 1 < len
                && bytes[pos] == b'x'
                && bytes[pos + 1].is_ascii_digit();
            if !is_tile_sep
                && pos < len
                && (bytes[pos].is_ascii_alphabetic() || bytes[pos] == b'_')
            {
                while pos < len && (bytes[pos].is_ascii_alphanumeric() || bytes[pos] == b'_') {
                    pos += 1;
                }
            }
            let suffix_str = &source[suffix_start..pos];

            if is_float || matches!(suffix_str, "f16" | "bf16" | "f32") {
                let fsuf = match suffix_str {
                    "" => FloatSuffix::None,
                    "f16" => FloatSuffix::F16,
                    "bf16" => FloatSuffix::BF16,
                    "f32" => FloatSuffix::F32,
                    other => {
                        return Err(LexError {
                            message: format!("unknown float literal suffix `{other}`"),
                            span: Span::new(start, pos),
                        });
                    }
                };
                tokens.push(Token {
                    kind: TokenKind::FloatLit(raw_num, fsuf),
                    span: Span::new(start, pos),
                });
            } else {
                let isuf = match suffix_str {
                    "" => IntSuffix::None,
                    "i32" => IntSuffix::I32,
                    "u32" => IntSuffix::U32,
                    "u64" => IntSuffix::U64,
                    other => {
                        return Err(LexError {
                            message: format!("unknown integer literal suffix `{other}`"),
                            span: Span::new(start, pos),
                        });
                    }
                };
                let val = raw_num.parse::<u64>().map_err(|_| LexError {
                    message: format!("integer literal out of range: `{raw_num}`"),
                    span: Span::new(start, pos),
                })?;
                tokens.push(Token {
                    kind: TokenKind::IntLit(val, isuf),
                    span: Span::new(start, pos),
                });
            }
            continue;
        }

        // Two-character and one-character tokens
        let next = if pos + 1 < len {
            Some(bytes[pos + 1])
        } else {
            None
        };
        let (kind, advance) = match (b, next) {
            (b'<', Some(b'=')) => (TokenKind::Le, 2),
            (b'<', Some(b'<')) => (TokenKind::Shl, 2),
            (b'>', Some(b'=')) => (TokenKind::Ge, 2),
            (b'>', Some(b'>')) => (TokenKind::Shr, 2),
            (b'=', Some(b'=')) => (TokenKind::EqEq, 2),
            (b'=', Some(b'>')) => (TokenKind::FatArrow, 2),
            (b'!', Some(b'=')) => (TokenKind::BangEq, 2),
            (b'-', Some(b'>')) => (TokenKind::Arrow, 2),
            (b'&', Some(b'&')) => (TokenKind::AmpAmp, 2),
            (b'|', Some(b'|')) => (TokenKind::PipePipe, 2),
            (b':', Some(b':')) => (TokenKind::ColonColon, 2),
            (b'.', Some(b'.')) => (TokenKind::DotDot, 2),
            (b'(', _) => (TokenKind::LParen, 1),
            (b')', _) => (TokenKind::RParen, 1),
            (b'[', _) => (TokenKind::LBracket, 1),
            (b']', _) => (TokenKind::RBracket, 1),
            (b'{', _) => (TokenKind::LBrace, 1),
            (b'}', _) => (TokenKind::RBrace, 1),
            (b'<', _) => (TokenKind::Lt, 1),
            (b'>', _) => (TokenKind::Gt, 1),
            (b'=', _) => (TokenKind::Eq, 1),
            (b'!', _) => (TokenKind::Bang, 1),
            (b'+', _) => (TokenKind::Plus, 1),
            (b'-', _) => (TokenKind::Minus, 1),
            (b'*', _) => (TokenKind::Star, 1),
            (b'/', _) => (TokenKind::Slash, 1),
            (b'%', _) => (TokenKind::Percent, 1),
            (b'&', _) => (TokenKind::Amp, 1),
            (b'|', _) => (TokenKind::Pipe, 1),
            (b'^', _) => (TokenKind::Caret, 1),
            (b',', _) => (TokenKind::Comma, 1),
            (b':', _) => (TokenKind::Colon, 1),
            (b';', _) => (TokenKind::Semi, 1),
            (b'.', _) => (TokenKind::Dot, 1),
            (b'@', _) => (TokenKind::At, 1),
            _ => {
                let ch = source[pos..].chars().next().unwrap_or('\0');
                return Err(LexError {
                    message: format!("unexpected character `{ch}`"),
                    span: Span::new(pos, pos + ch.len_utf8()),
                });
            }
        };
        pos += advance;
        tokens.push(Token {
            kind,
            span: Span::new(start, pos),
        });
    }

    tokens.push(Token {
        kind: TokenKind::Eof,
        span: Span::new(len, len),
    });
    Ok(tokens)
}

fn lex_int_suffix(source: &str, pos: &mut usize) -> Result<IntSuffix, LexError> {
    let bytes = source.as_bytes();
    let len = bytes.len();
    let start = *pos;
    if *pos < len && (bytes[*pos].is_ascii_alphabetic() || bytes[*pos] == b'_') {
        while *pos < len && (bytes[*pos].is_ascii_alphanumeric() || bytes[*pos] == b'_') {
            *pos += 1;
        }
    }
    match &source[start..*pos] {
        "" => Ok(IntSuffix::None),
        "i32" => Ok(IntSuffix::I32),
        "u32" => Ok(IntSuffix::U32),
        "u64" => Ok(IntSuffix::U64),
        other => Err(LexError {
            message: format!("unknown integer literal suffix `{other}`"),
            span: Span::new(start, *pos),
        }),
    }
}
