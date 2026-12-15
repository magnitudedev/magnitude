//! Seismic recursive-descent + Pratt parser (frozen Gate 0A EBNF grammar).

use crate::span::Span;
use crate::types::DType;

use super::ast::*;
use super::lexer::{lex, LexError, Token, TokenKind};
use super::types::{CollectiveOp, LeaseState, MemoryScope, ReduceOp};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParseError {
    pub message: String,
    pub span: Span,
}

impl std::fmt::Display for ParseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "parse error at {:?}: {}", self.span, self.message)
    }
}

impl std::error::Error for ParseError {}

impl From<LexError> for ParseError {
    fn from(e: LexError) -> Self {
        Self {
            message: e.message,
            span: e.span,
        }
    }
}

fn sp(start: u32, end: u32) -> Span {
    Span { start, end }
}

pub fn parse_module(source: &str) -> Result<ModuleAst, ParseError> {
    let tokens = lex(source)?;
    let mut parser = Parser::new(tokens);
    parser.parse_module()
}

struct Parser {
    tokens: Vec<Token>,
    pos: usize,
    allow_struct_lit: bool,
}

impl Parser {
    fn new(tokens: Vec<Token>) -> Self {
        Self {
            tokens,
            pos: 0,
            allow_struct_lit: true,
        }
    }

    fn parse_expr_no_struct_lit(&mut self) -> Result<Expr, ParseError> {
        let prev = self.allow_struct_lit;
        self.allow_struct_lit = false;
        let res = self.parse_expr();
        self.allow_struct_lit = prev;
        res
    }

    fn peek(&self) -> &Token {
        self.tokens
            .get(self.pos)
            .unwrap_or_else(|| self.tokens.last().expect("tokens always end with Eof"))
    }

    fn peek_kind(&self) -> &TokenKind {
        &self.peek().kind
    }

    fn peek_n(&self, offset: usize) -> &Token {
        self.tokens
            .get(self.pos + offset)
            .unwrap_or_else(|| self.tokens.last().expect("tokens always end with Eof"))
    }

    fn bump(&mut self) -> Token {
        let tok = self.peek().clone();
        if self.pos + 1 < self.tokens.len() {
            self.pos += 1;
        }
        tok
    }

    fn span(&self) -> Span {
        self.peek().span
    }

    fn prev_span(&self) -> Span {
        if self.pos > 0 {
            self.tokens[self.pos - 1].span
        } else {
            self.span()
        }
    }

    fn eat(&mut self, kind: &TokenKind) -> bool {
        if self.peek_kind() == kind {
            self.bump();
            true
        } else {
            false
        }
    }

    fn expect(&mut self, kind: &TokenKind) -> Result<Token, ParseError> {
        if self.peek_kind() == kind {
            Ok(self.bump())
        } else {
            Err(ParseError {
                message: format!("expected `{kind:?}`, found `{:?}`", self.peek_kind()),
                span: self.span(),
            })
        }
    }

    fn expect_ident(&mut self) -> Result<(String, Span), ParseError> {
        let tok = self.peek().clone();
        match tok.kind {
            TokenKind::Ident(s) => {
                self.bump();
                Ok((s, tok.span))
            }
            _ => Err(ParseError {
                message: format!("expected identifier, found `{:?}`", tok.kind),
                span: tok.span,
            }),
        }
    }

    fn expect_gt(&mut self) -> Result<Span, ParseError> {
        match self.peek_kind() {
            TokenKind::Gt => Ok(self.bump().span),
            TokenKind::Shr => {
                // Split `>>` into two `>` tokens when closing nested `<...<...>>`
                let tok_sp = self.tokens[self.pos].span;
                let mid = tok_sp.start.saturating_add(1).min(tok_sp.end);
                self.tokens[self.pos] = Token {
                    kind: TokenKind::Gt,
                    span: sp(mid, tok_sp.end),
                };
                Ok(sp(tok_sp.start, mid))
            }
            other => Err(ParseError {
                message: format!("expected `>`, found `{other:?}`"),
                span: self.span(),
            }),
        }
    }

    fn parse_module(&mut self) -> Result<ModuleAst, ParseError> {
        let mut items = Vec::new();
        while !matches!(self.peek_kind(), TokenKind::Eof) {
            let item = match self.peek_kind() {
                TokenKind::Ident(word) if word == "native" => Item::Native(self.parse_native_decl()?),
                TokenKind::KwEnum => Item::Enum(self.parse_enum_decl()?),
                TokenKind::KwStruct => Item::Struct(self.parse_struct_decl()?),
                TokenKind::KwConst => Item::Const(self.parse_const_decl()?),
                TokenKind::KwRepr => Item::Repr(self.parse_repr_decl()?),
                TokenKind::KwExact | TokenKind::KwFn => Item::Fn(self.parse_fn_decl()?),
                other => {
                    return Err(ParseError {
                        message: format!(
                            "expected top-level `enum`, `struct`, `const`, `repr`, `fn`, or `native`, found `{other:?}`"
                        ),
                        span: self.span(),
                    });
                }
            };
            items.push(item);
        }
        Ok(ModuleAst { items })
    }

    fn parse_native_decl(&mut self) -> Result<NativeDecl, ParseError> {
        let start = self.bump().span.start;
        let (entry, _) = self.expect_ident()?;
        self.expect(&TokenKind::KwFor)?;
        let (backend, _) = self.expect_ident()?;
        self.expect(&TokenKind::Ident("from".into()))?;
        let path = self.bump();
        let TokenKind::AssetPath(source_path) = path.kind else {
            return Err(ParseError { message: "expected a quoted asset path".into(), span: path.span });
        };
        self.expect(&TokenKind::LBrace)?;
        let mut launches = Vec::new();
        loop {
            self.expect(&TokenKind::Ident("launch".into()))?;
            let (kernel, _) = self.expect_ident()?;
            self.expect(&TokenKind::LBrace)?;
            let groups = self.parse_launch_axes("threadgroups")?;
            let group_extent = self.parse_launch_axes("threads_per_threadgroup")?;
            let shared_bytes = if self.eat(&TokenKind::Ident("shared_bytes".into())) {
                self.expect(&TokenKind::LParen)?;
                let bytes = self.parse_expr()?;
                self.expect(&TokenKind::RParen)?;
                self.expect(&TokenKind::Semi)?;
                Some(bytes)
            } else {
                None
            };
            self.expect(&TokenKind::RBrace)?;
            launches.push(NativeLaunchDecl { kernel, groups, group_extent, shared_bytes });
            if self.eat(&TokenKind::RBrace) {
                break;
            }
        }
        Ok(NativeDecl { entry, backend, source_path, launches, span: sp(start, self.prev_span().end) })
    }

    fn parse_launch_axes(&mut self, keyword: &str) -> Result<[Expr; 3], ParseError> {
        self.expect(&TokenKind::Ident(keyword.into()))?;
        self.expect(&TokenKind::LParen)?;
        let x = self.parse_expr()?;
        self.expect(&TokenKind::Comma)?;
        let y = self.parse_expr()?;
        self.expect(&TokenKind::Comma)?;
        let z = self.parse_expr()?;
        self.expect(&TokenKind::RParen)?;
        self.expect(&TokenKind::Semi)?;
        Ok([x, y, z])
    }

    fn parse_enum_decl(&mut self) -> Result<EnumDecl, ParseError> {
        let start = self.expect(&TokenKind::KwEnum)?.span.start;
        let (name, _) = self.expect_ident()?;
        let staged_params = self.parse_optional_staged_params()?;
        self.expect(&TokenKind::LBrace)?;
        let mut variants = Vec::new();
        while !matches!(self.peek_kind(), TokenKind::RBrace | TokenKind::Eof) {
            let (vname, vstart) = self.expect_ident()?;
            let payload = if self.eat(&TokenKind::LParen) {
                let ty = self.parse_type()?;
                self.expect(&TokenKind::RParen)?;
                Some(ty)
            } else {
                None
            };
            let vend = self.prev_span().end;
            variants.push(VariantAst {
                name: vname,
                payload,
                span: sp(vstart.start, vend),
            });
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        let end = self.expect(&TokenKind::RBrace)?.span.end;
        Ok(EnumDecl {
            name,
            staged_params,
            variants,
            span: sp(start, end),
        })
    }

    fn parse_struct_decl(&mut self) -> Result<StructDecl, ParseError> {
        let start = self.expect(&TokenKind::KwStruct)?.span.start;
        let (name, _) = self.expect_ident()?;
        let staged_params = self.parse_optional_staged_params()?;
        self.expect(&TokenKind::LBrace)?;
        let mut fields = Vec::new();
        while !matches!(self.peek_kind(), TokenKind::RBrace | TokenKind::Eof) {
            let (fname, fstart) = self.expect_ident()?;
            self.expect(&TokenKind::Colon)?;
            let ty = self.parse_type()?;
            let fend = self.prev_span().end;
            fields.push(FieldAst {
                name: fname,
                ty,
                span: sp(fstart.start, fend),
            });
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        let end = self.expect(&TokenKind::RBrace)?.span.end;
        Ok(StructDecl {
            name,
            staged_params,
            fields,
            span: sp(start, end),
        })
    }

    fn parse_const_decl(&mut self) -> Result<ConstDecl, ParseError> {
        let start = self.expect(&TokenKind::KwConst)?.span.start;
        let (name, _) = self.expect_ident()?;
        self.expect(&TokenKind::Colon)?;
        let ty = self.parse_type()?;
        self.expect(&TokenKind::Eq)?;
        let value = self.parse_expr()?;
        let end = self.expect(&TokenKind::Semi)?.span.end;
        Ok(ConstDecl {
            name,
            ty,
            value,
            span: sp(start, end),
        })
    }

    fn parse_repr_decl(&mut self) -> Result<ReprDecl, ParseError> {
        let start = self.expect(&TokenKind::KwRepr)?.span.start;
        let (name, _) = self.expect_ident()?;
        let bound = if self.eat(&TokenKind::Colon) {
            let (bname, bspan) = self.expect_ident()?;
            Some(parse_repr_bound_name(&bname, bspan)?)
        } else {
            None
        };
        self.expect(&TokenKind::LBrace)?;
        let mut group = None;
        let mut super_block = None;
        let mut sub_block = None;
        let mut planes = Vec::new();
        let mut luts = Vec::new();
        let mut grids = Vec::new();
        let mut wires = Vec::new();
        let mut layouts: Option<Vec<SpannedIdent>> = None;
        let mut operands: Option<Vec<SpannedIdent>> = None;
        let mut methods = Vec::new();
        while !matches!(self.peek_kind(), TokenKind::RBrace | TokenKind::Eof) {
            match self.peek_kind() {
                TokenKind::KwExact | TokenKind::KwFn => {
                    methods.push(self.parse_fn_decl()?);
                }
                TokenKind::Ident(s) if s == "group" => {
                    let gspan = self.bump().span;
                    if group.is_some() {
                        return Err(ParseError {
                            message: "duplicate `group` declaration inside `repr`".into(),
                            span: gspan,
                        });
                    }
                    self.expect(&TokenKind::Eq)?;
                    let val = self.parse_const_u32_expr()?;
                    self.expect(&TokenKind::Semi)?;
                    group = Some(val);
                }
                TokenKind::Ident(s) if s == "super_block" => {
                    let sspan = self.bump().span;
                    if super_block.is_some() {
                        return Err(ParseError {
                            message: "duplicate `super_block` declaration inside `repr`".into(),
                            span: sspan,
                        });
                    }
                    self.expect(&TokenKind::Eq)?;
                    let val = self.parse_const_u32_expr()?;
                    self.expect(&TokenKind::Semi)?;
                    super_block = Some(val);
                }
                TokenKind::Ident(s) if s == "sub_block" => {
                    let sspan = self.bump().span;
                    if sub_block.is_some() {
                        return Err(ParseError {
                            message: "duplicate `sub_block` declaration inside `repr`".into(),
                            span: sspan,
                        });
                    }
                    self.expect(&TokenKind::Eq)?;
                    let val = self.parse_const_u32_expr()?;
                    self.expect(&TokenKind::Semi)?;
                    sub_block = Some(val);
                }
                TokenKind::Ident(s) if s == "plane" => {
                    let pstart = self.bump().span.start;
                    let (pname, _) = self.expect_ident()?;
                    self.expect(&TokenKind::Colon)?;
                    let ty = self.parse_type()?;
                    let scope = if self.eat(&TokenKind::At) {
                        let (sname, sspan) = self.expect_ident()?;
                        let sc = PlaneScope::from_name(&sname).ok_or_else(|| ParseError {
                            message: format!(
                                "unknown plane scope `@{sname}`; expected `@elem`, `@sub`, `@super`, or `@carried`"
                            ),
                            span: sspan,
                        })?;
                        Some(sc)
                    } else {
                        None
                    };
                    let pend = self.expect(&TokenKind::Semi)?.span.end;
                    planes.push(ReprPlaneAst {
                        name: pname,
                        ty,
                        scope,
                        span: sp(pstart, pend),
                    });
                }
                TokenKind::Ident(s) if s == "lut" => {
                    luts.push(self.parse_repr_lut()?);
                }
                TokenKind::Ident(s) if s == "grid" => {
                    grids.push(self.parse_repr_grid()?);
                }
                TokenKind::Ident(s) if s == "wire" => {
                    wires.push(self.parse_repr_wire()?);
                }
                TokenKind::Ident(s) if s == "layouts" => {
                    let lspan = self.bump().span;
                    if layouts.is_some() {
                        return Err(ParseError {
                            message: "duplicate `layouts` declaration inside `repr`".into(),
                            span: lspan,
                        });
                    }
                    self.expect(&TokenKind::Eq)?;
                    let list = self.parse_bracket_ident_list()?;
                    self.expect(&TokenKind::Semi)?;
                    layouts = Some(list);
                }
                TokenKind::Ident(s) if s == "operands" => {
                    let ospan = self.bump().span;
                    if operands.is_some() {
                        return Err(ParseError {
                            message: "duplicate `operands` declaration inside `repr`".into(),
                            span: ospan,
                        });
                    }
                    self.expect(&TokenKind::Eq)?;
                    let list = self.parse_bracket_ident_list()?;
                    self.expect(&TokenKind::Semi)?;
                    operands = Some(list);
                }
                other => {
                    return Err(ParseError {
                        message: format!(
                            "expected `group`, `super_block`, `sub_block`, `plane`, `lut`, `grid`, `wire`, `layouts`, `operands`, or `fn` inside `repr`, found `{other:?}`"
                        ),
                        span: self.span(),
                    });
                }
            }
        }
        let end = self.expect(&TokenKind::RBrace)?.span.end;
        Ok(ReprDecl {
            name,
            bound,
            group,
            super_block,
            sub_block,
            planes,
            luts,
            grids,
            wires,
            layouts,
            operands,
            methods,
            span: sp(start, end),
        })
    }

    fn parse_path_string(&mut self) -> Result<(String, Span), ParseError> {
        let (first, first_sp) = self.expect_ident()?;
        let mut out = first;
        let mut end = first_sp.end;
        while self.eat(&TokenKind::ColonColon) {
            let (seg, seg_sp) = self.expect_ident()?;
            out.push_str("::");
            out.push_str(&seg);
            end = seg_sp.end;
        }
        Ok((out, sp(first_sp.start, end)))
    }

    fn parse_bracket_ident_list(&mut self) -> Result<Vec<SpannedIdent>, ParseError> {
        self.expect(&TokenKind::LBracket)?;
        let mut items = Vec::new();
        while !matches!(self.peek_kind(), TokenKind::RBracket | TokenKind::Eof) {
            let (name, span) = self.expect_ident()?;
            items.push(SpannedIdent { name, span });
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        self.expect(&TokenKind::RBracket)?;
        Ok(items)
    }

    fn parse_repr_lut(&mut self) -> Result<ReprLutAst, ParseError> {
        let start = self.bump().span.start; // `lut`
        let (name, _) = self.expect_ident()?;
        self.expect(&TokenKind::Eq)?;
        let (table_ref, _) = self.parse_path_string()?;
        let end = self.expect(&TokenKind::Semi)?.span.end;
        Ok(ReprLutAst {
            name,
            table_ref,
            span: sp(start, end),
        })
    }

    fn parse_repr_grid(&mut self) -> Result<ReprGridAst, ParseError> {
        let start = self.bump().span.start; // `grid`
        let (name, _) = self.expect_ident()?;
        self.expect(&TokenKind::Eq)?;
        let (table_ref, _) = self.parse_path_string()?;
        self.expect(&TokenKind::LParen)?;

        let mut lanes: Option<u32> = None;
        let mut signs: Option<GridSignsAst> = None;
        let mut has_delta = false;
        let mut delta_shift: Option<u32> = None;
        let mut entry_bits: Option<u32> = None;

        while !matches!(self.peek_kind(), TokenKind::RParen | TokenKind::Eof) {
            let (opt, opt_sp) = self.expect_ident()?;
            match opt.as_str() {
                "lanes" => {
                    self.expect(&TokenKind::Eq)?;
                    lanes = Some(self.parse_const_u32_expr()?);
                }
                "signs" => {
                    self.expect(&TokenKind::Eq)?;
                    let (sname, sspan) = self.expect_ident()?;
                    let gs = GridSignsAst::from_name(&sname).ok_or_else(|| ParseError {
                        message: format!(
                            "unknown grid signs `{sname}`; expected `parity7`, `explicit8`, or `none`"
                        ),
                        span: sspan,
                    })?;
                    signs = Some(gs);
                }
                "delta" => {
                    has_delta = true;
                    if self.eat(&TokenKind::Eq) {
                        delta_shift = Some(self.parse_const_u32_expr()?);
                    }
                }
                "entry_bits" => {
                    self.expect(&TokenKind::Eq)?;
                    entry_bits = Some(self.parse_const_u32_expr()?);
                }
                other => {
                    return Err(ParseError {
                        message: format!(
                            "unknown `grid` option `{other}`; expected `lanes`, `signs`, `delta`, or `entry_bits`"
                        ),
                        span: opt_sp,
                    });
                }
            }
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        self.expect(&TokenKind::RParen)?;
        let end = self.expect(&TokenKind::Semi)?.span.end;
        let lanes = lanes.ok_or_else(|| ParseError {
            message: "`grid` declaration requires `lanes = N`".into(),
            span: sp(start, end),
        })?;
        let signs = signs.ok_or_else(|| ParseError {
            message: "`grid` declaration requires `signs = parity7 | explicit8 | none`".into(),
            span: sp(start, end),
        })?;
        Ok(ReprGridAst {
            name,
            table_ref,
            lanes,
            signs,
            has_delta,
            delta_shift,
            entry_bits,
            span: sp(start, end),
        })
    }

    fn parse_repr_wire(&mut self) -> Result<ReprWireAst, ParseError> {
        let start = self.bump().span.start; // `wire`
        let (name, _) = self.expect_ident()?;
        self.expect(&TokenKind::LParen)?;

        let mut packet_bytes: Option<u32> = None;
        let mut grid_planes: Option<WireGridPlanesAst> = None;

        while !matches!(self.peek_kind(), TokenKind::RParen | TokenKind::Eof) {
            let (opt, opt_sp) = self.expect_ident()?;
            match opt.as_str() {
                "packet_bytes" => {
                    self.expect(&TokenKind::Eq)?;
                    packet_bytes = Some(self.parse_const_u32_expr()?);
                }
                "grid_planes" => {
                    self.expect(&TokenKind::Eq)?;
                    grid_planes = Some(self.parse_wire_grid_planes()?);
                }
                other => {
                    return Err(ParseError {
                        message: format!(
                            "unknown `wire` option `{other}`; expected `packet_bytes` or `grid_planes`"
                        ),
                        span: opt_sp,
                    });
                }
            }
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        self.expect(&TokenKind::RParen)?;

        let mut routes = Vec::new();
        let end = if self.eat(&TokenKind::Semi) {
            self.prev_span().end
        } else {
            self.expect(&TokenKind::LBrace)?;
            while !matches!(self.peek_kind(), TokenKind::RBrace | TokenKind::Eof) {
                let (kw, kw_sp) = self.expect_ident()?;
                if kw != "route" {
                    return Err(ParseError {
                        message: format!("expected `route` inside `wire` block, found `{kw}`"),
                        span: kw_sp,
                    });
                }
                let (plane, _) = self.expect_ident()?;
                self.expect(&TokenKind::Eq)?;
                let route = self.parse_bit_route_expr()?;
                let rend = self.expect(&TokenKind::Semi)?.span.end;
                routes.push(WireRouteAst {
                    plane,
                    route,
                    span: sp(kw_sp.start, rend),
                });
            }
            self.expect(&TokenKind::RBrace)?.span.end
        };

        let packet_bytes = packet_bytes.ok_or_else(|| ParseError {
            message: "`wire` declaration requires `packet_bytes = N`".into(),
            span: sp(start, end),
        })?;
        Ok(ReprWireAst {
            name,
            packet_bytes,
            grid_planes,
            routes,
            span: sp(start, end),
        })
    }

    fn parse_wire_grid_planes(&mut self) -> Result<WireGridPlanesAst, ParseError> {
        let start = self.span().start;
        // Forms:
        //   1x32 | 32x32 | 128x128
        //   e8m0 @ 1x32 | f32 @ 128x128
        //   (1, 32) | (e8m0, 1, 32)
        //   [1, 32]
        if self.eat(&TokenKind::LParen) {
            let scale = if matches!(self.peek_kind(), TokenKind::Ident(_)) {
                let (s, _) = self.expect_ident()?;
                self.expect(&TokenKind::Comma)?;
                Some(s)
            } else {
                None
            };
            let rows = self.parse_const_u32_expr()?;
            self.expect(&TokenKind::Comma)?;
            let cols = self.parse_const_u32_expr()?;
            let end = self.expect(&TokenKind::RParen)?.span.end;
            return Ok(WireGridPlanesAst {
                rows,
                cols,
                scale,
                span: sp(start, end),
            });
        }
        if self.eat(&TokenKind::LBracket) {
            let rows = self.parse_const_u32_expr()?;
            self.expect(&TokenKind::Comma)?;
            let cols = self.parse_const_u32_expr()?;
            let end = self.expect(&TokenKind::RBracket)?.span.end;
            return Ok(WireGridPlanesAst {
                rows,
                cols,
                scale: None,
                span: sp(start, end),
            });
        }
        let scale = if matches!(self.peek_kind(), TokenKind::Ident(_)) {
            let (s, _) = self.expect_ident()?;
            self.expect(&TokenKind::At)?;
            Some(s)
        } else {
            None
        };
        let rows_tok = self.bump();
        let rows = match rows_tok.kind {
            TokenKind::IntLit(v, _) => u32::try_from(v).map_err(|_| ParseError {
                message: "grid_planes rows out of u32 range".into(),
                span: rows_tok.span,
            })?,
            other => {
                return Err(ParseError {
                    message: format!("expected grid tile dimension like `1x32`, found `{other:?}`"),
                    span: rows_tok.span,
                });
            }
        };
        let (xcols, xspan) = self.expect_ident()?;
        let cols_str = xcols.strip_prefix('x').ok_or_else(|| ParseError {
            message: format!("expected `x<cols>` in grid_planes tile, found `{xcols}`"),
            span: xspan,
        })?;
        let cols = cols_str.parse::<u32>().map_err(|_| ParseError {
            message: format!("invalid grid_planes column count in `{xcols}`"),
            span: xspan,
        })?;
        Ok(WireGridPlanesAst {
            rows,
            cols,
            scale,
            span: sp(start, xspan.end),
        })
    }

    fn parse_bit_route_expr(&mut self) -> Result<BitRouteExpr, ParseError> {
        let first = self.parse_bit_route_atom()?;
        if !matches!(self.peek_kind(), TokenKind::Pipe) {
            return Ok(first);
        }
        let start = first.span().start;
        let mut parts = vec![first];
        while self.eat(&TokenKind::Pipe) {
            parts.push(self.parse_bit_route_atom()?);
        }
        let end = parts.last().map(|p| p.span().end).unwrap_or(start);
        Ok(BitRouteExpr::Concat {
            parts,
            span: sp(start, end),
        })
    }

    fn parse_bit_route_atom(&mut self) -> Result<BitRouteExpr, ParseError> {
        if self.eat(&TokenKind::LParen) {
            let inner = self.parse_bit_route_expr()?;
            self.expect(&TokenKind::RParen)?;
            return Ok(inner);
        }
        let (name, nspan) = self.expect_ident()?;
        match name.as_str() {
            "run" => {
                self.expect(&TokenKind::LParen)?;
                let base = self.parse_const_u32_expr()?;
                self.expect(&TokenKind::Comma)?;
                let bits = self.parse_const_u32_expr()?;
                let end = self.expect(&TokenKind::RParen)?.span.end;
                Ok(BitRouteExpr::Run {
                    base,
                    bits,
                    span: sp(nspan.start, end),
                })
            }
            "split" => {
                self.expect(&TokenKind::LParen)?;
                let base = self.parse_const_u32_expr()?;
                self.expect(&TokenKind::Comma)?;
                let bits = self.parse_const_u32_expr()?;
                self.expect(&TokenKind::Comma)?;
                let span_elems = self.parse_const_u32_expr()?;
                let end = self.expect(&TokenKind::RParen)?.span.end;
                Ok(BitRouteExpr::Split {
                    base,
                    bits,
                    span_elems,
                    span: sp(nspan.start, end),
                })
            }
            "strided" => {
                self.expect(&TokenKind::LParen)?;
                let base = self.parse_const_u32_expr()?;
                self.expect(&TokenKind::Comma)?;
                let bits = self.parse_const_u32_expr()?;
                self.expect(&TokenKind::Comma)?;
                let stride = self.parse_const_u32_expr()?;
                let end = self.expect(&TokenKind::RParen)?.span.end;
                Ok(BitRouteExpr::Strided {
                    base,
                    bits,
                    stride,
                    span: sp(nspan.start, end),
                })
            }
            "grouped" => {
                self.expect(&TokenKind::LParen)?;
                let base = self.parse_const_u32_expr()?;
                self.expect(&TokenKind::Comma)?;
                let bits = self.parse_const_u32_expr()?;
                self.expect(&TokenKind::Comma)?;
                let per = self.parse_const_u32_expr()?;
                self.expect(&TokenKind::Comma)?;
                let step = self.parse_const_u32_expr()?;
                self.expect(&TokenKind::Comma)?;
                let stride = self.parse_const_u32_expr()?;
                let end = self.expect(&TokenKind::RParen)?.span.end;
                Ok(BitRouteExpr::Grouped {
                    base,
                    bits,
                    per,
                    step,
                    stride,
                    span: sp(nspan.start, end),
                })
            }
            "tiled" => {
                self.expect(&TokenKind::LParen)?;
                let base = self.parse_const_u32_expr()?;
                self.expect(&TokenKind::Comma)?;
                let bits = self.parse_const_u32_expr()?;
                self.expect(&TokenKind::Comma)?;
                self.expect(&TokenKind::LBracket)?;
                self.expect(&TokenKind::LParen)?;
                let e0 = self.parse_const_u32_expr()?;
                self.expect(&TokenKind::Comma)?;
                let s0 = self.parse_const_u32_expr()?;
                self.expect(&TokenKind::RParen)?;
                self.expect(&TokenKind::Comma)?;
                self.expect(&TokenKind::LParen)?;
                let e1 = self.parse_const_u32_expr()?;
                self.expect(&TokenKind::Comma)?;
                let s1 = self.parse_const_u32_expr()?;
                self.expect(&TokenKind::RParen)?;
                self.eat(&TokenKind::Comma);
                self.expect(&TokenKind::RBracket)?;
                let end = self.expect(&TokenKind::RParen)?.span.end;
                Ok(BitRouteExpr::Tiled {
                    base,
                    bits,
                    dims: [(e0, s0), (e1, s1)],
                    span: sp(nspan.start, end),
                })
            }
            "k_scales" => {
                let end = if self.eat(&TokenKind::LParen) {
                    self.expect(&TokenKind::RParen)?.span.end
                } else {
                    nspan.end
                };
                Ok(BitRouteExpr::KScales {
                    span: sp(nspan.start, end),
                })
            }
            "segments" => {
                self.expect(&TokenKind::LBrace)?;
                let mut segments = Vec::new();
                while !matches!(self.peek_kind(), TokenKind::RBrace | TokenKind::Eof) {
                    let seg_start = self.span().start;
                    let from = self.parse_const_u32_expr()?;
                    self.expect(&TokenKind::DotDot)?;
                    self.expect(&TokenKind::FatArrow)?;
                    let route = self.parse_bit_route_expr()?;
                    let seg_end = route.span().end;
                    segments.push(BitRouteSegment {
                        from,
                        route,
                        span: sp(seg_start, seg_end),
                    });
                    if !self.eat(&TokenKind::Comma) {
                        break;
                    }
                }
                let end = self.expect(&TokenKind::RBrace)?.span.end;
                Ok(BitRouteExpr::Segments {
                    segments,
                    span: sp(nspan.start, end),
                })
            }
            "f16" => {
                self.expect(&TokenKind::LParen)?;
                let parts = self.parse_bit_route_expr()?;
                let exponent = if self.eat(&TokenKind::Comma) {
                    if matches!(self.peek_kind(), TokenKind::Ident(s) if s == "exp" || s == "exponent")
                    {
                        self.bump();
                        self.expect(&TokenKind::Eq)?;
                    }
                    self.parse_const_i32_expr()?
                } else {
                    0
                };
                let end = self.expect(&TokenKind::RParen)?.span.end;
                Ok(BitRouteExpr::F16 {
                    parts: Box::new(parts),
                    exponent,
                    span: sp(nspan.start, end),
                })
            }
            "lookup" => {
                self.expect(&TokenKind::LParen)?;
                let (table, _) = self.parse_path_string()?;
                self.expect(&TokenKind::Comma)?;
                let part = self.parse_bit_route_expr()?;
                let end = self.expect(&TokenKind::RParen)?.span.end;
                Ok(BitRouteExpr::Lookup {
                    table,
                    part: Box::new(part),
                    span: sp(nspan.start, end),
                })
            }
            "e2m1_pos_zero" => {
                self.expect(&TokenKind::LParen)?;
                let part = self.parse_bit_route_expr()?;
                let end = self.expect(&TokenKind::RParen)?.span.end;
                Ok(BitRouteExpr::Lookup {
                    table: "e2m1_pos_zero".to_owned(),
                    part: Box::new(part),
                    span: sp(nspan.start, end),
                })
            }
            "tq1_digits" => {
                self.expect(&TokenKind::LParen)?;
                if matches!(self.peek_kind(), TokenKind::Ident(s) if s == "byte") {
                    self.bump();
                    self.expect(&TokenKind::Eq)?;
                }
                let byte = self.parse_const_u32_expr()?;
                let end = self.expect(&TokenKind::RParen)?.span.end;
                Ok(BitRouteExpr::Tq1Digits {
                    byte,
                    span: sp(nspan.start, end),
                })
            }
            other => Err(ParseError {
                message: format!(
                    "unknown bit-route combinator `{other}`; expected `run`, `split`, `strided`, `grouped`, `tiled`, `k_scales`, `segments`, `f16`, `lookup`, `e2m1_pos_zero`, or `tq1_digits`"
                ),
                span: nspan,
            }),
        }
    }

    fn parse_const_i32_expr(&mut self) -> Result<i32, ParseError> {
        let mut lhs = self.parse_const_i32_mul()?;
        loop {
            if self.eat(&TokenKind::Plus) {
                let rhs = self.parse_const_i32_mul()?;
                lhs = lhs.checked_add(rhs).ok_or_else(|| ParseError {
                    message: "constant integer overflow".into(),
                    span: self.prev_span(),
                })?;
            } else if self.eat(&TokenKind::Minus) {
                let rhs = self.parse_const_i32_mul()?;
                lhs = lhs.checked_sub(rhs).ok_or_else(|| ParseError {
                    message: "constant integer overflow".into(),
                    span: self.prev_span(),
                })?;
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    fn parse_const_i32_mul(&mut self) -> Result<i32, ParseError> {
        let mut lhs = self.parse_const_i32_atom()?;
        loop {
            if self.eat(&TokenKind::Star) {
                let rhs = self.parse_const_i32_atom()?;
                lhs = lhs.checked_mul(rhs).ok_or_else(|| ParseError {
                    message: "constant integer overflow".into(),
                    span: self.prev_span(),
                })?;
            } else if self.eat(&TokenKind::Slash) {
                let rhs = self.parse_const_i32_atom()?;
                if rhs == 0 {
                    return Err(ParseError {
                        message: "division by zero in constant expression".into(),
                        span: self.prev_span(),
                    });
                }
                lhs /= rhs;
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    fn parse_const_i32_atom(&mut self) -> Result<i32, ParseError> {
        if self.eat(&TokenKind::Minus) {
            let v = self.parse_const_i32_atom()?;
            return v.checked_neg().ok_or_else(|| ParseError {
                message: "constant integer overflow".into(),
                span: self.prev_span(),
            });
        }
        if self.eat(&TokenKind::LParen) {
            let v = self.parse_const_i32_expr()?;
            self.expect(&TokenKind::RParen)?;
            return Ok(v);
        }
        let tok = self.bump();
        match tok.kind {
            TokenKind::IntLit(v, _) => i32::try_from(v).map_err(|_| ParseError {
                message: format!("integer literal `{v}` out of i32 range"),
                span: tok.span,
            }),
            other => Err(ParseError {
                message: format!("expected integer constant, found `{other:?}`"),
                span: tok.span,
            }),
        }
    }

    fn parse_const_u32_expr(&mut self) -> Result<u32, ParseError> {
        let start = self.span().start;
        let v = self.parse_const_i32_expr()?;
        u32::try_from(v).map_err(|_| ParseError {
            message: format!("expected non-negative integer constant, found `{v}`"),
            span: sp(start, self.prev_span().end),
        })
    }

    fn parse_fn_decl(&mut self) -> Result<FnDecl, ParseError> {
        let start = self.span().start;
        let is_exact = self.eat(&TokenKind::KwExact);
        self.expect(&TokenKind::KwFn)?;
        let (name, _) = self.expect_ident()?;
        let staged_params = self.parse_optional_staged_params()?;

        self.expect(&TokenKind::LParen)?;
        let mut params = Vec::new();
        while !matches!(self.peek_kind(), TokenKind::RParen | TokenKind::Eof) {
            let pstart = self.span().start;
            // Allow `self` receiver parameter inside `repr` methods.
            if matches!(self.peek_kind(), TokenKind::Ident(s) if s == "self")
                && !matches!(self.peek_n(1).kind, TokenKind::Colon)
            {
                let self_tok = self.bump();
                params.push(ParamAst {
                    modifier: ParamModifier::None,
                    name: "self".to_owned(),
                    ty: TypeExpr::Named {
                        name: "Self".to_owned(),
                        args: Vec::new(),
                    },
                    span: self_tok.span,
                });
                if !self.eat(&TokenKind::Comma) {
                    break;
                }
                continue;
            }
            let (pname, _) = self.expect_ident()?;
            self.expect(&TokenKind::Colon)?;
            let modifier = if self.eat(&TokenKind::KwWitness) {
                ParamModifier::Witness
            } else if self.eat(&TokenKind::KwExact) {
                ParamModifier::Exact
            } else {
                ParamModifier::None
            };
            let ty = self.parse_type()?;
            let pend = self.prev_span().end;
            params.push(ParamAst {
                modifier,
                name: pname,
                ty,
                span: sp(pstart, pend),
            });
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        self.expect(&TokenKind::RParen)?;

        let return_spec = if self.eat(&TokenKind::Arrow) {
            Some(self.parse_return_spec()?)
        } else {
            None
        };

        let mut where_predicates = Vec::new();
        if self.eat(&TokenKind::KwWhere) {
            while !matches!(
                self.peek_kind(),
                TokenKind::LBrace | TokenKind::KwExact | TokenKind::Eof
            ) {
                where_predicates.push(self.parse_expr_no_struct_lit()?);
                if !self.eat(&TokenKind::Comma) {
                    break;
                }
            }
        }

        let body = self.parse_block()?;
        let end = body.span.end;
        Ok(FnDecl {
            is_exact,
            name,
            staged_params,
            params,
            return_spec,
            where_predicates,
            body,
            span: sp(start, end),
        })
    }

    fn parse_optional_staged_params(&mut self) -> Result<Vec<StagedParamAst>, ParseError> {
        if !self.eat(&TokenKind::Lt) {
            return Ok(Vec::new());
        }
        let mut out = Vec::new();
        // Plain comma-separated Rust-style generics in any order:
        // `<dim M, dim K, const ACT: GluActivation, const GLU_LIMIT: Option<f32>, A: Float, W: Numeric>`
        while !matches!(self.peek_kind(), TokenKind::Gt | TokenKind::Shr | TokenKind::Eof) {
            if self.eat(&TokenKind::KwDim) {
                let start = self.prev_span().start;
                let (name, nspan) = self.expect_ident()?;
                out.push(StagedParamAst::Dim {
                    name,
                    span: sp(start, nspan.end),
                });
            } else if self.eat(&TokenKind::KwConst) {
                let start = self.prev_span().start;
                let (name, _) = self.expect_ident()?;
                self.expect(&TokenKind::Colon)?;
                let cty = self.parse_const_type()?;
                let end = self.prev_span().end;
                out.push(StagedParamAst::Const {
                    name,
                    ty: cty,
                    span: sp(start, end),
                });
            } else if matches!(self.peek_kind(), TokenKind::KwRepr) {
                return Err(ParseError {
                    message: "`repr` keyword is not allowed inside `<...>`; write `A: Float, W: Numeric` directly".into(),
                    span: self.span(),
                });
            } else {
                let (name, nspan) = self.expect_ident()?;
                let (bound, end) = if self.eat(&TokenKind::Colon) {
                    let (bname, bspan) = self.expect_ident()?;
                    (Some(parse_repr_bound_name(&bname, bspan)?), bspan.end)
                } else {
                    (None, nspan.end)
                };
                out.push(StagedParamAst::Repr {
                    name,
                    bound,
                    span: sp(nspan.start, end),
                });
            }
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        self.expect_gt()?;
        Ok(out)
    }

    fn parse_const_type(&mut self) -> Result<ConstTypeAst, ParseError> {
        let (name, _) = self.expect_ident()?;
        match name.as_str() {
            "bool" => Ok(ConstTypeAst::Bool),
            "i32" => Ok(ConstTypeAst::I32),
            "u32" => Ok(ConstTypeAst::U32),
            "u64" => Ok(ConstTypeAst::U64),
            "f32" => Ok(ConstTypeAst::F32),
            "Option" => {
                self.expect(&TokenKind::Lt)?;
                let inner = self.parse_const_type()?;
                self.expect_gt()?;
                Ok(ConstTypeAst::Option(Box::new(inner)))
            }
            _ => Ok(ConstTypeAst::Named(name)),
        }
    }

    fn parse_return_spec(&mut self) -> Result<ReturnSpec, ParseError> {
        if self.eat(&TokenKind::LParen) {
            let mut items = Vec::new();
            while !matches!(self.peek_kind(), TokenKind::RParen | TokenKind::Eof) {
                let is_exact = self.eat(&TokenKind::KwExact);
                let ty = self.parse_type()?;
                items.push((is_exact, ty));
                if !self.eat(&TokenKind::Comma) {
                    break;
                }
            }
            self.expect(&TokenKind::RParen)?;
            Ok(ReturnSpec::Tuple(items))
        } else {
            let is_exact = self.eat(&TokenKind::KwExact);
            let ty = self.parse_type()?;
            Ok(ReturnSpec::Single { is_exact, ty })
        }
    }

    fn parse_type(&mut self) -> Result<TypeExpr, ParseError> {
        match self.peek_kind().clone() {
            TokenKind::Amp => {
                self.bump();
                if matches!(self.peek_kind(), TokenKind::Ident(s) if s == "Ring") {
                    self.bump();
                    self.expect(&TokenKind::Lt)?;
                    let flight = self.parse_dim_expr()?;
                    self.expect(&TokenKind::Comma)?;
                    let lanes = self.parse_dim_expr()?;
                    self.expect(&TokenKind::Comma)?;
                    let payload = self.parse_type()?;
                    self.expect_gt()?;
                    return Ok(TypeExpr::RingRef {
                        flight: Box::new(flight),
                        lanes: Box::new(lanes),
                        payload: Box::new(payload),
                    });
                }
                let modifier = if self.eat(&TokenKind::KwMut) {
                    ViewModifier::Mut
                } else {
                    ViewModifier::Shared
                };
                let shape = self.parse_bracket_shape()?;
                let elem = self.parse_type()?;
                let layout = if self.eat(&TokenKind::At) {
                    Some(self.parse_layout_attr()?)
                } else {
                    None
                };
                Ok(TypeExpr::ViewRef {
                    modifier,
                    shape,
                    elem: Box::new(elem),
                    layout,
                })
            }
            TokenKind::LBracket => {
                // Owned shape-first tensor value: `[W] f32`, `[W, W] f32`, `[O, H] A`
                let shape = self.parse_bracket_shape()?;
                let elem = self.parse_type()?;
                Ok(TypeExpr::Shaped {
                    shape,
                    elem: Box::new(elem),
                })
            }
            TokenKind::LParen => {
                self.bump();
                let mut elems = Vec::new();
                while !matches!(self.peek_kind(), TokenKind::RParen | TokenKind::Eof) {
                    elems.push(self.parse_type()?);
                    if !self.eat(&TokenKind::Comma) {
                        break;
                    }
                }
                self.expect(&TokenKind::RParen)?;
                Ok(TypeExpr::Tuple(elems))
            }
            TokenKind::Ident(ref name) => {
                if let Some(dt) = DType::from_name(name) {
                    self.bump();
                    return Ok(TypeExpr::Scalar(dt));
                }
                if let Some(pe) = PackedElemType::from_name(name) {
                    self.bump();
                    return Ok(TypeExpr::PackedElem(pe));
                }
                let name = name.clone();
                self.bump();
                match name.as_str() {
                    "Option" => {
                        self.expect(&TokenKind::Lt)?;
                        let inner = self.parse_type()?;
                        self.expect_gt()?;
                        Ok(TypeExpr::Option(Box::new(inner)))
                    }
                    "Index" => {
                        self.expect(&TokenKind::Lt)?;
                        let bound = self.parse_dim_expr()?;
                        self.expect_gt()?;
                        Ok(TypeExpr::Index {
                            bound: Box::new(bound),
                        })
                    }
                    "Range" => {
                        self.expect(&TokenKind::Lt)?;
                        let bound = self.parse_dim_expr()?;
                        self.expect_gt()?;
                        Ok(TypeExpr::Range {
                            bound: Box::new(bound),
                        })
                    }
                    "Lease" => {
                        self.expect(&TokenKind::Lt)?;
                        let payload = self.parse_type()?;
                        self.expect(&TokenKind::Comma)?;
                        let (state_name, state_span) = self.expect_ident()?;
                        let state = match state_name.as_str() {
                            "InFlight" => LeaseState::InFlight,
                            "Streaming" => LeaseState::Streaming,
                            "Ready" => LeaseState::Ready,
                            "Draining" => LeaseState::Draining,
                            "Retired" => LeaseState::Retired,
                            other => {
                                return Err(ParseError {
                                    message: format!("unknown Lease state `{other}`"),
                                    span: state_span,
                                });
                            }
                        };
                        self.expect_gt()?;
                        Ok(TypeExpr::Lease {
                            payload: Box::new(payload),
                            state,
                        })
                    }
                    _ => {
                        let args = if self.eat(&TokenKind::Lt) {
                            let a = self.parse_generic_args_inner()?;
                            self.expect_gt()?;
                            a
                        } else {
                            Vec::new()
                        };
                        Ok(TypeExpr::Named { name, args })
                    }
                }
            }
            other => Err(ParseError {
                message: format!("expected type, found `{other:?}`"),
                span: self.span(),
            }),
        }
    }

    fn parse_bracket_shape(&mut self) -> Result<Vec<Expr>, ParseError> {
        self.expect(&TokenKind::LBracket)?;
        let mut dims = Vec::new();
        while !matches!(self.peek_kind(), TokenKind::RBracket | TokenKind::Eof) {
            dims.push(self.parse_dim_expr()?);
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        self.expect(&TokenKind::RBracket)?;
        Ok(dims)
    }

    fn parse_layout_attr(&mut self) -> Result<LayoutAttrAst, ParseError> {
        let (name, sp) = self.expect_ident()?;
        match name.as_str() {
            "Slab" => {
                self.expect(&TokenKind::LParen)?;
                let arg = self.parse_expr()?;
                self.expect(&TokenKind::RParen)?;
                Ok(LayoutAttrAst::Slab(Box::new(arg)))
            }
            "Paged" => {
                let arg = if self.eat(&TokenKind::LParen) {
                    let e = self.parse_expr()?;
                    self.expect(&TokenKind::RParen)?;
                    Some(Box::new(e))
                } else {
                    None
                };
                Ok(LayoutAttrAst::Paged(arg))
            }
            other => Err(ParseError {
                message: format!("expected `Slab` or `Paged`, found `{other}`"),
                span: sp,
            }),
        }
    }

    /// Parses a dimension expression (arithmetic / parens / tuples, stopping before `,`, `>`, `]`, `;`).
    fn parse_dim_expr(&mut self) -> Result<Expr, ParseError> {
        self.parse_add_expr()
    }

    fn parse_generic_args_inner(&mut self) -> Result<Vec<GenericArgAst>, ParseError> {
        let mut args = Vec::new();
        while !matches!(self.peek_kind(), TokenKind::Gt | TokenKind::Shr | TokenKind::Eof) {
            if self.eat(&TokenKind::DotDot) {
                args.push(GenericArgAst::Wildcard);
            } else {
                // Try dim/value expression first if it's a literal or arithmetic expr,
                // otherwise parse as type if it's a compound type (`&...`, `[...]`, `Option<...>`, etc.).
                let saved = self.pos;
                let arg = match self.peek_kind() {
                    TokenKind::Amp | TokenKind::LBracket => GenericArgAst::Type(self.parse_type()?),
                    TokenKind::IntLit(_, _)
                    | TokenKind::FloatLit(_, _)
                    | TokenKind::KwTrue
                    | TokenKind::KwFalse
                    | TokenKind::Minus => GenericArgAst::Expr(self.parse_dim_expr()?),
                    _ => {
                        // Try type; if followed by arithmetic operator, re-parse as expr.
                        if let Ok(ty) = self.parse_type() {
                            if matches!(
                                self.peek_kind(),
                                TokenKind::Plus
                                    | TokenKind::Minus
                                    | TokenKind::Star
                                    | TokenKind::Slash
                                    | TokenKind::Percent
                            ) {
                                self.pos = saved;
                                GenericArgAst::Expr(self.parse_dim_expr()?)
                            } else {
                                GenericArgAst::Type(ty)
                            }
                        } else {
                            self.pos = saved;
                            GenericArgAst::Expr(self.parse_dim_expr()?)
                        }
                    }
                };
                args.push(arg);
            }
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        Ok(args)
    }

    // -----------------------------------------------------------------------
    // Blocks & Statements
    // -----------------------------------------------------------------------

    fn parse_block(&mut self) -> Result<Block, ParseError> {
        let start = self.span().start;
        let is_exact = self.eat(&TokenKind::KwExact);
        self.expect(&TokenKind::LBrace)?;
        let mut stmts = Vec::new();
        let mut tail = None;

        while !matches!(self.peek_kind(), TokenKind::RBrace | TokenKind::Eof) {
            match self.peek_kind() {
                TokenKind::KwLet => {
                    stmts.push(self.parse_let_stmt(false)?);
                }
                TokenKind::KwExact if matches!(self.peek_n(1).kind, TokenKind::KwLet) => {
                    self.bump();
                    stmts.push(self.parse_let_stmt(true)?);
                }
                TokenKind::KwExact
                    if matches!(&self.peek_n(1).kind, TokenKind::Ident(s) if s == "collective")
                        && matches!(self.peek_n(2).kind, TokenKind::Ident(_)) =>
                {
                    self.bump();
                    stmts.push(self.parse_collective_stmt(true)?);
                }
                TokenKind::Ident(s)
                    if s == "collective" && matches!(self.peek_n(1).kind, TokenKind::Ident(_)) =>
                {
                    stmts.push(self.parse_collective_stmt(false)?);
                }
                TokenKind::KwPar if matches!(self.peek_n(1).kind, TokenKind::KwFor) => {
                    let s = self.parse_par_for_stmt()?;
                    if matches!(self.peek_kind(), TokenKind::RBrace) {
                        if let Stmt::ParFor {
                            pat,
                            domain,
                            body,
                            span,
                        } = s
                        {
                            if body.tail.is_some() {
                                tail = Some(Box::new(Expr {
                                    kind: ExprKind::ParFor {
                                        pat,
                                        domain: Box::new(domain),
                                        body,
                                    },
                                    span,
                                }));
                                break;
                            }
                            stmts.push(Stmt::ParFor {
                                pat,
                                domain,
                                body,
                                span,
                            });
                        }
                    } else {
                        stmts.push(s);
                    }
                }
                TokenKind::KwFor => {
                    stmts.push(self.parse_seq_for_stmt()?);
                }
                TokenKind::KwReduceByIndex => {
                    stmts.push(self.parse_reduce_by_index_stmt()?);
                }
                TokenKind::KwPublish => {
                    stmts.push(self.parse_publish_stmt()?);
                }
                TokenKind::KwReturn => {
                    let rstart = self.bump().span.start;
                    let value = if matches!(self.peek_kind(), TokenKind::Semi | TokenKind::RBrace) {
                        None
                    } else {
                        Some(self.parse_expr()?)
                    };
                    let rend = if self.eat(&TokenKind::Semi) {
                        self.prev_span().end
                    } else {
                        self.prev_span().end
                    };
                    stmts.push(Stmt::Return {
                        value,
                        span: sp(rstart, rend),
                    });
                }
                _ => {
                    let expr = self.parse_expr()?;
                    let estart = expr.span.start;
                    if self.eat(&TokenKind::Eq) {
                        let rhs = self.parse_expr()?;
                        let end = self.expect(&TokenKind::Semi)?.span.end;
                        stmts.push(Stmt::Assign {
                            target: expr,
                            value: rhs,
                            span: sp(estart, end),
                        });
                    } else if self.eat(&TokenKind::KwInto) {
                        let target = self.parse_expr()?;
                        let end = self.expect(&TokenKind::Semi)?.span.end;
                        stmts.push(Stmt::IntoAssign {
                            value: expr,
                            target,
                            span: sp(estart, end),
                        });
                    } else if self.eat(&TokenKind::Semi) {
                        let end = self.prev_span().end;
                        stmts.push(Stmt::Expr {
                            expr,
                            has_semi: true,
                            span: sp(estart, end),
                        });
                    } else if matches!(self.peek_kind(), TokenKind::RBrace) {
                        tail = Some(Box::new(expr));
                        break;
                    } else if expr_ends_with_block(&expr) {
                        let end = expr.span.end;
                        stmts.push(Stmt::Expr {
                            expr,
                            has_semi: false,
                            span: sp(estart, end),
                        });
                    } else {
                        return Err(ParseError {
                            message: format!(
                                "expected `;`, `=`, `into`, or `}}`, found `{:?}`",
                                self.peek_kind()
                            ),
                            span: self.span(),
                        });
                    }
                }
            }
        }

        let end = self.expect(&TokenKind::RBrace)?.span.end;
        Ok(Block {
            is_exact,
            stmts,
            tail,
            span: sp(start, end),
        })
    }

    fn parse_let_stmt(&mut self, is_exact: bool) -> Result<Stmt, ParseError> {
        let start = self.expect(&TokenKind::KwLet)?.span.start;
        let pat = self.parse_pat()?;
        let ty = if self.eat(&TokenKind::Colon) {
            Some(self.parse_type()?)
        } else {
            None
        };
        self.expect(&TokenKind::Eq)?;
        let value = self.parse_expr()?;
        let end = self.expect(&TokenKind::Semi)?.span.end;
        Ok(Stmt::Let {
            is_exact,
            pat,
            ty,
            value,
            span: sp(start, end),
        })
    }

    fn parse_par_for_stmt(&mut self) -> Result<Stmt, ParseError> {
        let start = self.expect(&TokenKind::KwPar)?.span.start;
        self.expect(&TokenKind::KwFor)?;
        let pat = self.parse_pat()?;
        self.expect(&TokenKind::KwIn)?;
        let domain = self.parse_expr_no_struct_lit()?;
        let body = self.parse_block()?;
        let end = body.span.end;
        Ok(Stmt::ParFor {
            pat,
            domain,
            body,
            span: sp(start, end),
        })
    }

    fn parse_seq_for_stmt(&mut self) -> Result<Stmt, ParseError> {
        let start = self.expect(&TokenKind::KwFor)?.span.start;
        let pat = self.parse_pat()?;
        self.expect(&TokenKind::KwIn)?;
        let domain = self.parse_expr_no_struct_lit()?;
        let body = self.parse_block()?;
        let end = body.span.end;
        Ok(Stmt::SeqFor {
            pat,
            domain,
            body,
            span: sp(start, end),
        })
    }

    fn parse_reduce_by_index_stmt(&mut self) -> Result<Stmt, ParseError> {
        let start = self.expect(&TokenKind::KwReduceByIndex)?.span.start;
        self.expect(&TokenKind::LParen)?;
        let law = self.parse_law_expr()?;
        self.expect(&TokenKind::RParen)?;
        self.expect(&TokenKind::KwFor)?;
        let pat = self.parse_pat()?;
        self.expect(&TokenKind::KwIn)?;
        let domain = self.parse_expr_no_struct_lit()?;
        let body = if matches!(self.peek_kind(), TokenKind::LBrace | TokenKind::KwExact) {
            self.parse_block()?
        } else {
            let vstart = self.span().start;
            let value = self.parse_expr()?;
            self.expect(&TokenKind::KwInto)?;
            let target = self.parse_expr()?;
            let vend = self.expect(&TokenKind::Semi)?.span.end;
            Block {
                is_exact: false,
                stmts: vec![Stmt::IntoAssign {
                    value,
                    target,
                    span: sp(vstart, vend),
                }],
                tail: None,
                span: sp(vstart, vend),
            }
        };
        let end = if self.eat(&TokenKind::Semi) {
            self.prev_span().end
        } else {
            body.span.end
        };
        Ok(Stmt::ReduceByIndex {
            law,
            pat,
            domain,
            body,
            span: sp(start, end),
        })
    }

    fn parse_publish_stmt(&mut self) -> Result<Stmt, ParseError> {
        let start = self.expect(&TokenKind::KwPublish)?.span.start;
        self.expect(&TokenKind::LParen)?;
        let mut targets = Vec::new();
        while !matches!(self.peek_kind(), TokenKind::RParen | TokenKind::Eof) {
            let (name, _) = self.expect_ident()?;
            targets.push(name);
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        self.expect(&TokenKind::RParen)?;
        let end = self.expect(&TokenKind::Semi)?.span.end;
        Ok(Stmt::Publish {
            targets,
            span: sp(start, end),
        })
    }

    fn parse_collective_stmt(&mut self, is_exact: bool) -> Result<Stmt, ParseError> {
        let (_, kw_span) = self.expect_ident()?;
        let start = kw_span.start;
        let (op_name, op_span) = self.expect_ident()?;
        self.expect(&TokenKind::LParen)?;

        let op = match op_name.as_str() {
            "all_reduce" => {
                let (red_name, red_span) = self.expect_ident()?;
                let red = ReduceOp::parse(&red_name).ok_or_else(|| ParseError {
                    message: format!("unknown collective reduce op `{red_name}`"),
                    span: red_span,
                })?;
                self.expect(&TokenKind::Comma)?;
                CollectiveOp::AllReduce(red)
            }
            "reduce_scatter" => {
                let (red_name, red_span) = self.expect_ident()?;
                let red = ReduceOp::parse(&red_name).ok_or_else(|| ParseError {
                    message: format!("unknown collective reduce op `{red_name}`"),
                    span: red_span,
                })?;
                self.expect(&TokenKind::Comma)?;
                CollectiveOp::ReduceScatter(red)
            }
            "all_gather" => CollectiveOp::AllGather,
            "send_recv" => CollectiveOp::SendRecv,
            other => {
                return Err(ParseError {
                    message: format!(
                        "unknown collective op `{other}` (expected `all_reduce`, `all_gather`, `reduce_scatter`, or `send_recv`)"
                    ),
                    span: op_span,
                });
            }
        };

        let (src, _) = self.expect_ident()?;
        self.expect(&TokenKind::Comma)?;
        let (dst, _) = self.expect_ident()?;

        let mut peer_rank: Option<Expr> = None;
        let mut scope = MemoryScope::MultiGpu;

        while self.eat(&TokenKind::Comma) {
            if matches!(self.peek_kind(), TokenKind::RParen) {
                break;
            }
            let (key, key_span) = self.expect_ident()?;
            self.expect(&TokenKind::Eq)?;
            match key.as_str() {
                "peer" => {
                    peer_rank = Some(self.parse_expr()?);
                }
                "scope" => {
                    let (scope_name, scope_span) = self.expect_ident()?;
                    scope = match scope_name.as_str() {
                        "cta" => MemoryScope::Cta,
                        "device" => MemoryScope::Device,
                        "multi_gpu" => MemoryScope::MultiGpu,
                        "system" => MemoryScope::System,
                        other => {
                            return Err(ParseError {
                                message: format!(
                                    "unknown memory scope `{other}` (expected `cta`, `device`, `multi_gpu`, or `system`)"
                                ),
                                span: scope_span,
                            });
                        }
                    };
                }
                other => {
                    return Err(ParseError {
                        message: format!(
                            "unknown collective named argument `{other}` (expected `peer` or `scope`)"
                        ),
                        span: key_span,
                    });
                }
            }
        }

        self.expect(&TokenKind::RParen)?;
        let end = self.expect(&TokenKind::Semi)?.span.end;
        Ok(Stmt::Collective {
            op,
            src,
            dst,
            peer_rank,
            scope,
            is_exact,
            span: sp(start, end),
        })
    }

    // -----------------------------------------------------------------------
    // Patterns
    // -----------------------------------------------------------------------

    fn parse_pat(&mut self) -> Result<Pat, ParseError> {
        match self.peek_kind().clone() {
            TokenKind::LParen => {
                let start = self.bump().span.start;
                let mut pats = Vec::new();
                while !matches!(self.peek_kind(), TokenKind::RParen | TokenKind::Eof) {
                    pats.push(self.parse_pat()?);
                    if !self.eat(&TokenKind::Comma) {
                        break;
                    }
                }
                let end = self.expect(&TokenKind::RParen)?.span.end;
                Ok(Pat::Tuple(pats, sp(start, end)))
            }
            TokenKind::Ident(name) => {
                let start_span = self.bump().span;
                if name == "_" {
                    return Ok(Pat::Wildcard(start_span));
                }
                if name == "Some" && self.eat(&TokenKind::LParen) {
                    let inner = self.parse_pat()?;
                    let end = self.expect(&TokenKind::RParen)?.span.end;
                    return Ok(Pat::Some(
                        Box::new(inner),
                        sp(start_span.start, end),
                    ));
                }
                if name == "None" && !matches!(self.peek_kind(), TokenKind::ColonColon) {
                    return Ok(Pat::None(start_span));
                }
                let mut path = vec![name];
                while self.eat(&TokenKind::ColonColon) {
                    let (seg, _) = self.expect_ident()?;
                    path.push(seg);
                }
                if self.eat(&TokenKind::LParen) {
                    let mut fields = Vec::new();
                    while !matches!(self.peek_kind(), TokenKind::RParen | TokenKind::Eof) {
                        fields.push(self.parse_pat()?);
                        if !self.eat(&TokenKind::Comma) {
                            break;
                        }
                    }
                    let end = self.expect(&TokenKind::RParen)?.span.end;
                    return Ok(Pat::Variant {
                        path,
                        fields: VariantPatFields::Tuple(fields),
                        span: sp(start_span.start, end),
                    });
                }
                if self.eat(&TokenKind::LBrace) {
                    let mut fields = Vec::new();
                    while !matches!(self.peek_kind(), TokenKind::RBrace | TokenKind::Eof) {
                        let (fname, _) = self.expect_ident()?;
                        let subpat = if self.eat(&TokenKind::Colon) {
                            Some(self.parse_pat()?)
                        } else {
                            None
                        };
                        fields.push((fname, subpat));
                        if !self.eat(&TokenKind::Comma) {
                            break;
                        }
                    }
                    let end = self.expect(&TokenKind::RBrace)?.span.end;
                    return Ok(Pat::Variant {
                        path,
                        fields: VariantPatFields::Struct(fields),
                        span: sp(start_span.start, end),
                    });
                }
                if path.len() > 1 {
                    let end = self.prev_span().end;
                    return Ok(Pat::Variant {
                        path,
                        fields: VariantPatFields::Unit,
                        span: sp(start_span.start, end),
                    });
                }
                let single = path.into_iter().next().unwrap();
                // UpperCamelCase standalone identifier in pattern position (e.g. `Failed`)
                if single.chars().next().is_some_and(|c| c.is_ascii_uppercase()) {
                    Ok(Pat::Variant {
                        path: vec![single],
                        fields: VariantPatFields::Unit,
                        span: start_span,
                    })
                } else {
                    Ok(Pat::Ident(single, start_span))
                }
            }
            other => Err(ParseError {
                message: format!("expected pattern, found `{other:?}`"),
                span: self.span(),
            }),
        }
    }

    // -----------------------------------------------------------------------
    // Laws & Pruning
    // -----------------------------------------------------------------------

    fn parse_law_expr(&mut self) -> Result<LawExpr, ParseError> {
        if self.eat(&TokenKind::LParen) {
            let start = self.prev_span().start;
            let mut fields = Vec::new();
            while !matches!(self.peek_kind(), TokenKind::RParen | TokenKind::Eof) {
                let (fname, _) = self.expect_ident()?;
                self.expect(&TokenKind::Colon)?;
                let sub = self.parse_law_expr()?;
                fields.push((fname, sub));
                if !self.eat(&TokenKind::Comma) {
                    break;
                }
            }
            let end = self.expect(&TokenKind::RParen)?.span.end;
            return Ok(LawExpr::Product {
                fields,
                span: sp(start, end),
            });
        }
        let (name, nspan) = self.expect_ident()?;
        if !name.chars().next().is_some_and(|c| c.is_ascii_uppercase()) {
            return Err(ParseError {
                message: format!("reduction law `{name}` must be UpperCamelCase"),
                span: nspan,
            });
        }
        let mut args = Vec::new();
        if self.eat(&TokenKind::Lt) {
            while !matches!(self.peek_kind(), TokenKind::Gt | TokenKind::Shr | TokenKind::Eof) {
                args.push(self.parse_dim_expr()?);
                if !self.eat(&TokenKind::Comma) {
                    break;
                }
            }
            self.expect_gt()?;
        }
        let end = self.prev_span().end;
        Ok(LawExpr::Named {
            name,
            args,
            span: sp(nspan.start, end),
        })
    }

    fn parse_prune_clause(&mut self) -> Result<PruneClause, ParseError> {
        let start = self.expect(&TokenKind::KwPruneWhen)?.span.start;
        self.expect(&TokenKind::LParen)?;
        let (rule_name, _) = self.expect_ident()?;
        self.expect(&TokenKind::LParen)?;
        let mut args = Vec::new();
        while !matches!(self.peek_kind(), TokenKind::RParen | TokenKind::Eof) {
            args.push(self.parse_expr()?);
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        self.expect(&TokenKind::RParen)?;
        let end = self.expect(&TokenKind::RParen)?.span.end;
        Ok(PruneClause {
            rule_name,
            args,
            span: sp(start, end),
        })
    }

    // -----------------------------------------------------------------------
    // Expressions (Pratt / precedence climbing)
    // -----------------------------------------------------------------------

    fn parse_expr(&mut self) -> Result<Expr, ParseError> {
        self.parse_or_expr()
    }

    fn parse_or_expr(&mut self) -> Result<Expr, ParseError> {
        let mut lhs = self.parse_and_expr()?;
        while self.eat(&TokenKind::PipePipe) {
            let rhs = self.parse_and_expr()?;
            let span = sp(lhs.span.start, rhs.span.end);
            lhs = Expr {
                kind: ExprKind::Binary {
                    op: BinaryOp::Or,
                    lhs: Box::new(lhs),
                    rhs: Box::new(rhs),
                },
                span,
            };
        }
        Ok(lhs)
    }

    fn parse_and_expr(&mut self) -> Result<Expr, ParseError> {
        let mut lhs = self.parse_cmp_expr()?;
        while self.eat(&TokenKind::AmpAmp) {
            let rhs = self.parse_cmp_expr()?;
            let span = sp(lhs.span.start, rhs.span.end);
            lhs = Expr {
                kind: ExprKind::Binary {
                    op: BinaryOp::And,
                    lhs: Box::new(lhs),
                    rhs: Box::new(rhs),
                },
                span,
            };
        }
        Ok(lhs)
    }

    fn parse_cmp_expr(&mut self) -> Result<Expr, ParseError> {
        let mut lhs = self.parse_range_expr()?;
        while let Some(op) = match self.peek_kind() {
            TokenKind::EqEq => Some(BinaryOp::Eq),
            TokenKind::BangEq => Some(BinaryOp::Ne),
            TokenKind::Lt => Some(BinaryOp::Lt),
            TokenKind::Le => Some(BinaryOp::Le),
            TokenKind::Gt => Some(BinaryOp::Gt),
            TokenKind::Ge => Some(BinaryOp::Ge),
            _ => None,
        } {
            self.bump();
            let rhs = self.parse_range_expr()?;
            let span = sp(lhs.span.start, rhs.span.end);
            lhs = Expr {
                kind: ExprKind::Binary {
                    op,
                    lhs: Box::new(lhs),
                    rhs: Box::new(rhs),
                },
                span,
            };
        }
        Ok(lhs)
    }

    fn parse_range_expr(&mut self) -> Result<Expr, ParseError> {
        let lhs = self.parse_bitor_expr()?;
        if self.eat(&TokenKind::DotDot) {
            let rhs = self.parse_bitor_expr()?;
            let span = sp(lhs.span.start, rhs.span.end);
            return Ok(Expr {
                kind: ExprKind::Range {
                    start: Box::new(lhs),
                    end: Box::new(rhs),
                },
                span,
            });
        }
        Ok(lhs)
    }

    fn parse_bitor_expr(&mut self) -> Result<Expr, ParseError> {
        let mut lhs = self.parse_bitxor_expr()?;
        while self.eat(&TokenKind::Pipe) {
            let rhs = self.parse_bitxor_expr()?;
            let span = sp(lhs.span.start, rhs.span.end);
            lhs = Expr {
                kind: ExprKind::Binary {
                    op: BinaryOp::BitOr,
                    lhs: Box::new(lhs),
                    rhs: Box::new(rhs),
                },
                span,
            };
        }
        Ok(lhs)
    }

    fn parse_bitxor_expr(&mut self) -> Result<Expr, ParseError> {
        let mut lhs = self.parse_bitand_expr()?;
        while self.eat(&TokenKind::Caret) {
            let rhs = self.parse_bitand_expr()?;
            let span = sp(lhs.span.start, rhs.span.end);
            lhs = Expr {
                kind: ExprKind::Binary {
                    op: BinaryOp::BitXor,
                    lhs: Box::new(lhs),
                    rhs: Box::new(rhs),
                },
                span,
            };
        }
        Ok(lhs)
    }

    fn parse_bitand_expr(&mut self) -> Result<Expr, ParseError> {
        let mut lhs = self.parse_shift_expr()?;
        while self.eat(&TokenKind::Amp) {
            let rhs = self.parse_shift_expr()?;
            let span = sp(lhs.span.start, rhs.span.end);
            lhs = Expr {
                kind: ExprKind::Binary {
                    op: BinaryOp::BitAnd,
                    lhs: Box::new(lhs),
                    rhs: Box::new(rhs),
                },
                span,
            };
        }
        Ok(lhs)
    }

    fn parse_shift_expr(&mut self) -> Result<Expr, ParseError> {
        let mut lhs = self.parse_add_expr()?;
        while let Some(op) = match self.peek_kind() {
            TokenKind::Shl => Some(BinaryOp::Shl),
            TokenKind::Shr => Some(BinaryOp::Shr),
            _ => None,
        } {
            self.bump();
            let rhs = self.parse_add_expr()?;
            let span = sp(lhs.span.start, rhs.span.end);
            lhs = Expr {
                kind: ExprKind::Binary {
                    op,
                    lhs: Box::new(lhs),
                    rhs: Box::new(rhs),
                },
                span,
            };
        }
        Ok(lhs)
    }

    fn parse_add_expr(&mut self) -> Result<Expr, ParseError> {
        let mut lhs = self.parse_mul_expr()?;
        while let Some(op) = match self.peek_kind() {
            TokenKind::Plus => Some(BinaryOp::Add),
            TokenKind::Minus => Some(BinaryOp::Sub),
            _ => None,
        } {
            self.bump();
            let rhs = self.parse_mul_expr()?;
            let span = sp(lhs.span.start, rhs.span.end);
            lhs = Expr {
                kind: ExprKind::Binary {
                    op,
                    lhs: Box::new(lhs),
                    rhs: Box::new(rhs),
                },
                span,
            };
        }
        Ok(lhs)
    }

    fn parse_mul_expr(&mut self) -> Result<Expr, ParseError> {
        let mut lhs = self.parse_unary_expr()?;
        while let Some(op) = match self.peek_kind() {
            TokenKind::Star => Some(BinaryOp::Mul),
            TokenKind::Slash => Some(BinaryOp::Div),
            TokenKind::Percent => Some(BinaryOp::Rem),
            _ => None,
        } {
            self.bump();
            let rhs = self.parse_unary_expr()?;
            let span = sp(lhs.span.start, rhs.span.end);
            lhs = Expr {
                kind: ExprKind::Binary {
                    op,
                    lhs: Box::new(lhs),
                    rhs: Box::new(rhs),
                },
                span,
            };
        }
        Ok(lhs)
    }

    fn parse_unary_expr(&mut self) -> Result<Expr, ParseError> {
        let start = self.span().start;
        if self.eat(&TokenKind::Minus) {
            let inner = self.parse_unary_expr()?;
            let end = inner.span.end;
            return Ok(Expr {
                kind: ExprKind::Unary {
                    op: UnaryOp::Neg,
                    expr: Box::new(inner),
                },
                span: sp(start, end),
            });
        }
        if self.eat(&TokenKind::Bang) {
            let inner = self.parse_unary_expr()?;
            let end = inner.span.end;
            return Ok(Expr {
                kind: ExprKind::Unary {
                    op: UnaryOp::Not,
                    expr: Box::new(inner),
                },
                span: sp(start, end),
            });
        }
        if matches!(self.peek_kind(), TokenKind::Amp)
            && matches!(self.peek_n(1).kind, TokenKind::KwMut)
        {
            self.bump();
            self.bump();
            let inner = self.parse_unary_expr()?;
            let end = inner.span.end;
            return Ok(Expr {
                kind: ExprKind::Unary {
                    op: UnaryOp::RefMut,
                    expr: Box::new(inner),
                },
                span: sp(start, end),
            });
        }
        self.parse_postfix_expr()
    }

    fn parse_postfix_expr(&mut self) -> Result<Expr, ParseError> {
        let mut expr = self.parse_primary_expr()?;
        loop {
            match self.peek_kind() {
                TokenKind::LParen => {
                    self.bump();
                    let args = self.parse_call_args()?;
                    let end = self.expect(&TokenKind::RParen)?.span.end;
                    let span = sp(expr.span.start, end);
                    expr = Expr {
                        kind: ExprKind::Call {
                            callee: Box::new(expr),
                            type_args: Vec::new(),
                            args,
                        },
                        span,
                    };
                }
                TokenKind::Lt
                    if matches!(expr.kind, ExprKind::Ident(_) | ExprKind::Path(_)) =>
                {
                    // Speculative lookahead for generic call `callee<...>(...)`
                    let saved = self.pos;
                    self.bump();
                    let parsed = self
                        .parse_generic_args_inner()
                        .and_then(|targs| self.expect_gt().map(|_| targs));
                    if let Ok(type_args) = parsed {
                        if self.eat(&TokenKind::LParen) {
                            let args = self.parse_call_args()?;
                            let end = self.expect(&TokenKind::RParen)?.span.end;
                            let span = sp(expr.span.start, end);
                            expr = Expr {
                                kind: ExprKind::Call {
                                    callee: Box::new(expr),
                                    type_args,
                                    args,
                                },
                                span,
                            };
                            continue;
                        }
                    }
                    self.pos = saved;
                    break;
                }
                TokenKind::LBracket => {
                    self.bump();
                    let mut indices = Vec::new();
                    while !matches!(self.peek_kind(), TokenKind::RBracket | TokenKind::Eof) {
                        if self.eat(&TokenKind::DotDot) {
                            indices.push(IndexArg::FullSlice);
                        } else {
                            let e = self.parse_expr()?;
                            match e.kind {
                                ExprKind::Range { start, end } => {
                                    indices.push(IndexArg::RangeSlice(*start, *end));
                                }
                                _ => indices.push(IndexArg::Expr(e)),
                            }
                        }
                        if !self.eat(&TokenKind::Comma) {
                            break;
                        }
                    }
                    let end = self.expect(&TokenKind::RBracket)?.span.end;
                    let span = sp(expr.span.start, end);
                    expr = Expr {
                        kind: ExprKind::Index {
                            receiver: Box::new(expr),
                            indices,
                        },
                        span,
                    };
                }
                TokenKind::Dot => {
                    self.bump();
                    let (field, fspan) = self.expect_ident()?;
                    if self.eat(&TokenKind::LParen) {
                        let args = self.parse_call_args()?;
                        let end = self.expect(&TokenKind::RParen)?.span.end;
                        let span = sp(expr.span.start, end);
                        expr = Expr {
                            kind: ExprKind::MethodCall {
                                receiver: Box::new(expr),
                                method: field,
                                args,
                            },
                            span,
                        };
                    } else {
                        let span = sp(expr.span.start, fspan.end);
                        expr = Expr {
                            kind: ExprKind::Field {
                                receiver: Box::new(expr),
                                field,
                            },
                            span,
                        };
                    }
                }
                _ => break,
            }
        }
        Ok(expr)
    }

    fn parse_call_args(&mut self) -> Result<Vec<Expr>, ParseError> {
        let mut args = Vec::new();
        while !matches!(self.peek_kind(), TokenKind::RParen | TokenKind::Eof) {
            args.push(self.parse_expr()?);
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        Ok(args)
    }

    fn parse_primary_expr(&mut self) -> Result<Expr, ParseError> {
        let tok = self.peek().clone();
        match tok.kind {
            TokenKind::IntLit(v, suf) => {
                self.bump();
                Ok(Expr {
                    kind: ExprKind::IntLit(v, suf),
                    span: tok.span,
                })
            }
            TokenKind::FloatLit(s, suf) => {
                self.bump();
                Ok(Expr {
                    kind: ExprKind::FloatLit(s, suf),
                    span: tok.span,
                })
            }
            TokenKind::KwTrue => {
                self.bump();
                Ok(Expr {
                    kind: ExprKind::BoolLit(true),
                    span: tok.span,
                })
            }
            TokenKind::KwFalse => {
                self.bump();
                Ok(Expr {
                    kind: ExprKind::BoolLit(false),
                    span: tok.span,
                })
            }
            TokenKind::KwInf => {
                self.bump();
                Ok(Expr {
                    kind: ExprKind::Inf,
                    span: tok.span,
                })
            }
            TokenKind::Ident(name) => {
                self.bump();
                if matches!(self.peek_kind(), TokenKind::ColonColon) {
                    let mut segs = vec![name];
                    while self.eat(&TokenKind::ColonColon) {
                        let (seg, _) = self.expect_ident()?;
                        segs.push(seg);
                    }
                    let end = self.prev_span().end;
                    Ok(Expr {
                        kind: ExprKind::Path(segs),
                        span: sp(tok.span.start, end),
                    })
                } else if self.allow_struct_lit
                    && name.chars().next().is_some_and(|c| c.is_ascii_uppercase())
                    && matches!(self.peek_kind(), TokenKind::LBrace)
                {
                    self.bump(); // `{`
                    let mut fields = Vec::new();
                    while !matches!(self.peek_kind(), TokenKind::RBrace | TokenKind::Eof) {
                        let (fname, _) = self.expect_ident()?;
                        let val = if self.eat(&TokenKind::Colon) {
                            Some(self.parse_expr()?)
                        } else {
                            None
                        };
                        fields.push((fname, val));
                        if !self.eat(&TokenKind::Comma) {
                            break;
                        }
                    }
                    let end = self.expect(&TokenKind::RBrace)?.span.end;
                    Ok(Expr {
                        kind: ExprKind::StructLit { name, fields },
                        span: sp(tok.span.start, end),
                    })
                } else {
                    Ok(Expr {
                        kind: ExprKind::Ident(name),
                        span: tok.span,
                    })
                }
            }
            TokenKind::LParen => {
                let start = self.bump().span.start;
                if self.eat(&TokenKind::RParen) {
                    return Ok(Expr {
                        kind: ExprKind::Tuple(Vec::new()),
                        span: sp(start, self.prev_span().end),
                    });
                }
                let first = self.parse_expr()?;
                if self.eat(&TokenKind::Comma) {
                    let mut elems = vec![first];
                    while !matches!(self.peek_kind(), TokenKind::RParen | TokenKind::Eof) {
                        elems.push(self.parse_expr()?);
                        if !self.eat(&TokenKind::Comma) {
                            break;
                        }
                    }
                    let end = self.expect(&TokenKind::RParen)?.span.end;
                    Ok(Expr {
                        kind: ExprKind::Tuple(elems),
                        span: sp(start, end),
                    })
                } else {
                    let end = self.expect(&TokenKind::RParen)?.span.end;
                    Ok(Expr {
                        kind: first.kind,
                        span: sp(start, end),
                    })
                }
            }
            TokenKind::LBrace | TokenKind::KwExact => {
                let block = self.parse_block()?;
                let span = block.span;
                Ok(Expr {
                    kind: ExprKind::Block(block),
                    span,
                })
            }
            TokenKind::KwIf => self.parse_if_expr(),
            TokenKind::KwMatch => self.parse_match_expr(),
            TokenKind::KwPar => {
                let start = self.bump().span.start;
                self.expect(&TokenKind::KwFor)?;
                let pat = self.parse_pat()?;
                self.expect(&TokenKind::KwIn)?;
                let domain = self.parse_expr_no_struct_lit()?;
                let body = self.parse_block()?;
                let end = body.span.end;
                Ok(Expr {
                    kind: ExprKind::ParFor {
                        pat,
                        domain: Box::new(domain),
                        body,
                    },
                    span: sp(start, end),
                })
            }
            TokenKind::KwStream => {
                let start = self.bump().span.start;
                self.expect(&TokenKind::KwFor)?;
                let pat = self.parse_pat()?;
                self.expect(&TokenKind::KwIn)?;
                let domain = self.parse_expr_no_struct_lit()?;
                let body = self.parse_block()?;
                let end = body.span.end;
                Ok(Expr {
                    kind: ExprKind::StreamFor {
                        pat,
                        domain: Box::new(domain),
                        body,
                    },
                    span: sp(start, end),
                })
            }
            TokenKind::KwReduce => {
                let start = self.bump().span.start;
                self.expect(&TokenKind::LParen)?;
                let law = self.parse_law_expr()?;
                let prune = if self.eat(&TokenKind::Comma) {
                    if matches!(self.peek_kind(), TokenKind::KwPruneWhen) {
                        Some(self.parse_prune_clause()?)
                    } else {
                        None
                    }
                } else {
                    None
                };
                self.expect(&TokenKind::RParen)?;
                self.expect(&TokenKind::KwFor)?;
                let pat = self.parse_pat()?;
                self.expect(&TokenKind::KwIn)?;
                let domain = self.parse_expr_no_struct_lit()?;
                let body = self.parse_block()?;
                let end = body.span.end;
                Ok(Expr {
                    kind: ExprKind::Reduce {
                        law,
                        prune,
                        pat,
                        domain: Box::new(domain),
                        body,
                    },
                    span: sp(start, end),
                })
            }
            TokenKind::KwScan => {
                let start = self.bump().span.start;
                self.expect(&TokenKind::LParen)?;
                let (recurrence, rspan) = self.expect_ident()?;
                if !recurrence
                    .chars()
                    .next()
                    .is_some_and(|c| c.is_ascii_uppercase())
                {
                    return Err(ParseError {
                        message: format!("scan recurrence `{recurrence}` must be UpperCamelCase"),
                        span: rspan,
                    });
                }
                self.expect(&TokenKind::Comma)?;
                let (init_kw, init_sp) = self.expect_ident()?;
                if init_kw != "init" {
                    return Err(ParseError {
                        message: format!("expected `init = <expr>` in `scan`, found `{init_kw}`"),
                        span: init_sp,
                    });
                }
                self.expect(&TokenKind::Eq)?;
                let init = self.parse_expr()?;
                self.expect(&TokenKind::RParen)?;
                self.expect(&TokenKind::KwFor)?;
                let pat = self.parse_pat()?;
                self.expect(&TokenKind::KwIn)?;
                let domain = self.parse_expr_no_struct_lit()?;
                let body = self.parse_block()?;
                let end = body.span.end;
                Ok(Expr {
                    kind: ExprKind::Scan {
                        recurrence,
                        init: Box::new(init),
                        pat,
                        domain: Box::new(domain),
                        body,
                    },
                    span: sp(start, end),
                })
            }
            TokenKind::KwContract => {
                let start = self.bump().span.start;
                self.expect(&TokenKind::KwFor)?;
                let pat = self.parse_pat()?;
                self.expect(&TokenKind::KwIn)?;
                let domain = self.parse_expr_no_struct_lit()?;
                self.expect(&TokenKind::LBrace)?;
                let pair = self.parse_expr()?;
                let end = self.expect(&TokenKind::RBrace)?.span.end;
                match pair.kind {
                    ExprKind::Tuple(mut elems) if elems.len() == 2 => {
                        let rhs = elems.pop().unwrap();
                        let lhs = elems.pop().unwrap();
                        Ok(Expr {
                            kind: ExprKind::Contract {
                                pat,
                                domain: Box::new(domain),
                                lhs: Box::new(lhs),
                                rhs: Box::new(rhs),
                            },
                            span: sp(start, end),
                        })
                    }
                    _ => Err(ParseError {
                        message: "`contract for` body must yield an explicit `(lhs, rhs)` pair"
                            .into(),
                        span: pair.span,
                    }),
                }
            }
            other => Err(ParseError {
                message: format!("expected expression, found `{other:?}`"),
                span: tok.span,
            }),
        }
    }

    fn parse_if_expr(&mut self) -> Result<Expr, ParseError> {
        let start = self.expect(&TokenKind::KwIf)?.span.start;
        if self.eat(&TokenKind::KwLet) {
            let pat = self.parse_pat()?;
            self.expect(&TokenKind::Eq)?;
            let scrutinee = self.parse_expr_no_struct_lit()?;
            let then_branch = self.parse_block()?;
            let else_branch = if self.eat(&TokenKind::KwElse) {
                if matches!(self.peek_kind(), TokenKind::KwIf) {
                    Some(Box::new(self.parse_if_expr()?))
                } else {
                    let b = self.parse_block()?;
                    let sp = b.span;
                    Some(Box::new(Expr {
                        kind: ExprKind::Block(b),
                        span: sp,
                    }))
                }
            } else {
                None
            };
            let end = else_branch
                .as_ref()
                .map_or(then_branch.span.end, |e| e.span.end);
            Ok(Expr {
                kind: ExprKind::IfLet {
                    pat,
                    scrutinee: Box::new(scrutinee),
                    then_branch,
                    else_branch,
                },
                span: sp(start, end),
            })
        } else {
            let cond = self.parse_expr_no_struct_lit()?;
            let then_branch = self.parse_block()?;
            let else_branch = if self.eat(&TokenKind::KwElse) {
                if matches!(self.peek_kind(), TokenKind::KwIf) {
                    Some(Box::new(self.parse_if_expr()?))
                } else {
                    let b = self.parse_block()?;
                    let sp = b.span;
                    Some(Box::new(Expr {
                        kind: ExprKind::Block(b),
                        span: sp,
                    }))
                }
            } else {
                None
            };
            let end = else_branch
                .as_ref()
                .map_or(then_branch.span.end, |e| e.span.end);
            Ok(Expr {
                kind: ExprKind::If {
                    cond: Box::new(cond),
                    then_branch,
                    else_branch,
                },
                span: sp(start, end),
            })
        }
    }

    fn parse_match_expr(&mut self) -> Result<Expr, ParseError> {
        let start = self.expect(&TokenKind::KwMatch)?.span.start;
        let scrutinee = self.parse_expr_no_struct_lit()?;
        self.expect(&TokenKind::LBrace)?;
        let mut arms = Vec::new();
        while !matches!(self.peek_kind(), TokenKind::RBrace | TokenKind::Eof) {
            let astart = self.span().start;
            let pat = self.parse_pat()?;
            self.expect(&TokenKind::FatArrow)?;
            let body = self.parse_expr()?;
            let aend = body.span.end;
            arms.push(MatchArm {
                pat,
                body,
                span: sp(astart, aend),
            });
            let _ = self.eat(&TokenKind::Comma);
        }
        let end = self.expect(&TokenKind::RBrace)?.span.end;
        Ok(Expr {
            kind: ExprKind::Match {
                scrutinee: Box::new(scrutinee),
                arms,
            },
            span: sp(start, end),
        })
    }
}

fn parse_repr_bound_name(name: &str, span: Span) -> Result<ReprBoundAst, ParseError> {
    match name {
        "Float" => Ok(ReprBoundAst::Float),
        "Numeric" => Ok(ReprBoundAst::Numeric),
        "Repr" => Ok(ReprBoundAst::Repr),
        "MultiPlane" => Ok(ReprBoundAst::MultiPlane),
        other => Err(ParseError {
            message: format!("unknown repr bound `{other}` (expected `Float`, `Numeric`, `Repr`, or `MultiPlane`)"),
            span,
        }),
    }
}

fn expr_ends_with_block(expr: &Expr) -> bool {
    matches!(
        expr.kind,
        ExprKind::If { .. }
            | ExprKind::IfLet { .. }
            | ExprKind::Match { .. }
            | ExprKind::Block(_)
            | ExprKind::ParFor { .. }
            | ExprKind::StreamFor { .. }
    )
}
