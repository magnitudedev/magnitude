//! Canonical printer: `parse(print(parse(x))) == parse(x)`.
//!
//! Headers print on one line, blocks indent by four spaces, comments are not preserved.
use super::ast::*;
use super::parser::{NOT_BP, RANGE_BP, UNARY_BP, binary_bp};
use std::fmt::Write;

pub(crate) fn print(file: &File) -> String {
    let mut p = Printer {
        out: String::new(),
        level: 0,
    };
    for constant in &file.constants {
        let _ = writeln!(p.out, "const {} = {}", constant.name.name, constant.value);
    }
    for function in &file.constant_functions {
        let parameters = function.parameters.iter().map(|parameter| parameter.name.as_str());
        let _ = write!(p.out, "const {}({}) = ", function.name.name, parameters.collect::<Vec<_>>().join(", "));
        p.expr(&function.body, 0);
        p.out.push('\n');
    }
    for (i, decl) in file.decls.iter().enumerate() {
        if i > 0 || !file.constants.is_empty() || !file.constant_functions.is_empty() {
            p.out.push('\n');
        }
        p.decl(decl);
    }
    p.out
}

struct Printer {
    out: String,
    level: usize,
}

impl Printer {
    fn indent(&mut self) {
        for _ in 0..self.level {
            self.out.push_str("    ");
        }
    }

    /// A `records (..)` line, at the current indent.
    fn records(&mut self, records: &[NativeRecordDecl]) {
        self.indent();
        self.out.push_str("records (");
        self.list(records, |p, record| match record {
            NativeRecordDecl::Parameter(name) => p.out.push_str(&name.name),
            NativeRecordDecl::Result { ordinal, .. } => {
                let _ = write!(p.out, "result {ordinal}");
            }
        });
        self.out.push_str(")\n");
    }

    fn list<T>(&mut self, items: &[T], mut item: impl FnMut(&mut Self, &T)) {
        for (i, it) in items.iter().enumerate() {
            if i > 0 {
                self.out.push_str(", ");
            }
            item(self, it);
        }
    }

    fn names(&mut self, names: &[Ident]) {
        self.list(names, |p, n| p.out.push_str(&n.name));
    }

    // ---- declarations ----

    fn decl(&mut self, decl: &Decl) {
        match decl {
            Decl::Fn(f) => {
                let _ = write!(self.out, "fn {}", f.name.name);
                self.signature(&f.signature);
                self.requires(&f.requires);
                if !f.records.is_empty() {
                    self.out.push_str(" records (");
                    self.list(&f.records, |p, record| match record {
                        NativeRecordDecl::Parameter(name) => p.out.push_str(&name.name),
                        NativeRecordDecl::Result { ordinal, .. } => {
                            let _ = write!(p.out, "result {ordinal}");
                        }
                    });
                    self.out.push(')');
                }
                self.predicates(&f.signature.predicates);
                self.out.push_str(":\n");
                self.block(&f.body);
            }
            Decl::Lower(l) => {
                let _ = write!(self.out, "lower {}", l.name.name);
                self.signature(&l.signature);
                let _ = write!(self.out, " for {}", l.target.name);
                self.requires(&l.requires);
                self.predicates(&l.predicates);
                self.out.push_str(":\n");
                self.block(&l.body);
            }
            Decl::Projection(p) => self.projection(p),
            Decl::Native(n) => {
                let escaped = n.source.replace('\\', "\\\\").replace('"', "\\\"");
                let _ = write!(
                    self.out,
                    "native {} for {} from \"{}\":\n",
                    n.function.name, n.target.name, escaped
                );
                self.level += 1;
                if !n.statics.is_empty() {
                    self.indent();
                    self.out.push_str("static (");
                    self.names(&n.statics);
                    self.out.push_str(")\n");
                }
                if !n.params.is_empty() {
                    self.indent();
                    self.native_params(&n.params, &[]);
                }
                if !n.elements.is_empty() {
                    self.indent();
                    self.out.push_str("elements (");
                    self.list(&n.elements, |p, elements| {
                        let _ = write!(p.out, "{} in [", elements.name.name);
                        p.names(&elements.dtypes);
                        p.out.push(']');
                    });
                    self.out.push_str(")\n");
                }
                if !n.records.is_empty() {
                    self.records(&n.records);
                }
                for term in &n.terms {
                    self.indent();
                    let _ = write!(self.out, "let {} = ", term.name.name);
                    self.expr(&term.value, 0);
                    self.out.push('\n');
                }
                if let Some(constraint) = &n.constraint {
                    self.indent();
                    self.out.push_str("where ");
                    self.expr(constraint, 0);
                    self.out.push('\n');
                }
                for (ordinal, scratch) in n.scratch.iter().enumerate() {
                    if let Some(project) = n.project.as_ref().filter(|p| p.scratch_before == ordinal) {
                        self.project(project);
                    }
                    self.indent();
                    self.native_scratch(scratch);
                    self.out.push('\n');
                }
                if let Some(project) = n.project.as_ref().filter(|p| p.scratch_before == n.scratch.len()) {
                    self.project(project);
                }
                for (ordinal, launch) in n.launches.iter().enumerate() {
                    let repeat = n.repeat.as_ref();
                    if let Some(repeat) = repeat.filter(|repeat| repeat.first == ordinal) {
                        self.indent();
                        self.out.push_str("repeat (");
                        self.expr(&repeat.count, 0);
                        self.out.push_str("):\n");
                        self.level += 1;
                    }
                    self.launch(launch, &[], &[]);
                    if repeat.is_some_and(|repeat| repeat.first + repeat.launches == ordinal + 1) {
                        self.level -= 1;
                    }
                }
                self.level -= 1;
            }
        }
    }

    fn launch(&mut self, launch: &NativeLaunchDecl, gate: &[Ident], variants: &[Vec<Ident>]) {
        self.indent();
        let _ = write!(self.out, "launch {}", launch.kernel.name);
        self.variants(gate);
        if let Some(before) = &launch.before {
            let _ = write!(self.out, " before {}", before.name);
        }
        if let Some(replaces) = &launch.replaces {
            let _ = write!(self.out, " replaces {}", replaces.name);
        }
        if let Some(barrier) = &launch.resident {
            let _ = write!(self.out, " resident ({})", barrier.name);
        }
        if let Some(when) = &launch.when {
            self.out.push_str(" when ");
            self.expr(when, 0);
        }
        self.out.push_str(":\n");
        self.level += 1;
        if !launch.params.is_empty() {
            self.indent();
            self.native_params(&launch.params, variants);
        }
        if let Some(constraint) = &launch.constraint {
            self.indent();
            self.out.push_str("where ");
            self.expr(constraint, 0);
            self.out.push('\n');
        }
        if !launch.reads.is_empty() {
            self.indent();
            self.out.push_str("reads (");
            self.list(&launch.reads, |p, name| p.out.push_str(&name.name));
            self.out.push_str(")\n");
        }
        if let Some(alike) = &launch.alike {
            self.indent();
            self.out.push_str("alike (");
            self.out.push_str(&alike.name);
            self.out.push_str(")\n");
        }
        if launch.staging {
            self.indent();
            self.out.push_str("staging\n");
        }
        if let Some(records) = &launch.records {
            self.records(records);
        }
        self.indent();
        self.out.push_str("threadgroups (");
        self.list(&launch.threadgroups, |p, expr| p.expr(expr, 0));
        self.out.push_str(")\n");
        if let Some(grid) = &launch.grid {
            self.indent();
            self.out.push_str("grid (");
            self.out.push_str(&grid.name);
            self.out.push_str(")\n");
        }
        self.conditions(&launch.conditions);
        self.indent();
        self.out.push_str("threads_per_threadgroup (");
        self.list(&launch.threads_per_threadgroup, |p, expr| p.expr(expr, 0));
        self.out.push_str(")\n");
        if let Some(bytes) = &launch.shared_bytes {
            self.indent();
            self.out.push_str("shared_bytes (");
            self.expr(bytes, 0);
            self.out.push_str(")\n");
        }
        self.level -= 1;
    }

    fn native_scratch(&mut self, scratch: &NativeScratchDecl) {
        let _ = write!(self.out, "scratch {} bytes (", scratch.name.name);
        self.expr(&scratch.bytes, 0);
        self.out.push(')');
        if scratch.sync {
            self.out.push_str(" sync");
        }
        if let Some(when) = &scratch.when {
            self.out.push_str(" when ");
            self.expr(when, 0);
        }
        // An expanded operand (`Formed`, `Emitted`) has no text of its own:
        // its `project` line and its projection's buffer write it.
        if let Some(ScratchOperandDecl::Declared { rows, when, formed, recipe }) = &scratch.operand {
            self.out.push_str(if *rows { " operand rows" } else { " operand" });
            if let Some(when) = when {
                self.out.push_str(" when ");
                self.expr(when, 0);
            }
            for (word, clause) in [("formed", formed), ("recipe", recipe)] {
                if let Some(clause) = clause {
                    let _ = write!(self.out, " {word} (");
                    self.expr(clause, 0);
                    self.out.push(')');
                }
            }
        }
    }

    fn emits(&mut self, emits: &[NativeEmitDecl]) {
        self.out.push_str("emits (");
        for (ordinal, emit) in emits.iter().enumerate() {
            if ordinal > 0 {
                self.out.push_str(", ");
            }
            let _ = write!(self.out, "result {}", emit.result);
            self.over(Some(&emit.over));
            self.norm(emit.norm.as_ref());
        }
        self.out.push(')');
    }

    fn conditions(&mut self, conditions: &[NativeConditionDecl]) {
        for condition in conditions {
            self.indent();
            self.out.push_str(condition.encoded.keyword());
            self.out.push_str(" (");
            self.out.push_str(&condition.word.name);
            if let Some(index) = &condition.index {
                self.out.push('[');
                self.expr(index, 0);
                self.out.push(']');
            }
            self.out.push_str(")\n");
        }
    }

    fn norm(&mut self, norm: Option<&OperandNormDecl>) {
        if let Some(norm) = norm {
            let _ = write!(self.out, " normed ({}, {})", norm.weight.name, norm.epsilon.name);
        }
    }

    fn variants(&mut self, variants: &[Ident]) {
        let names = variants.iter().map(|variant| variant.name.as_str()).collect::<Vec<_>>();
        if !names.is_empty() {
            let _ = write!(self.out, " for {}", names.join(" | "));
        }
    }

    fn over(&mut self, over: Option<&NativeProjectOver>) {
        let Some(over) = over else { return };
        self.out.push_str(" over (");
        self.expr(&over.rows, 0);
        self.out.push_str(", ");
        self.expr(&over.width, 0);
        self.out.push(')');
    }

    fn project(&mut self, project: &NativeProjectDecl) {
        self.indent();
        if project.weights.is_empty() && !project.emits.is_empty() {
            let _ = write!(self.out, "project {} ", project.projection.name);
            self.emits(&project.emits);
            self.out.push('\n');
            return;
        }
        let _ = write!(self.out, "project {} {} (", project.projection.name, project.variant.name);
        let mut at = 0;
        let weight = |printer: &mut Self, at: &mut usize| {
            match project.weight_planes[*at].as_slice() {
                [] => printer.out.push_str(&project.weights[*at].name),
                planes => {
                    let planes: Vec<&str> = planes.iter().map(|plane| plane.name.as_str()).collect();
                    let _ = write!(printer.out, "planes ({})", planes.join(", "));
                }
            }
            printer.over(project.weight_overs[*at].as_ref());
            *at += 1;
        };
        if project.served.is_empty() {
            for ordinal in 0..project.weights.len() {
                if ordinal > 0 {
                    self.out.push_str(", ");
                }
                weight(self, &mut at);
            }
        } else {
            for (segment, count) in project.served.iter().enumerate() {
                if segment > 0 {
                    self.out.push_str(", ");
                }
                if *count == 1 {
                    weight(self, &mut at);
                } else {
                    self.out.push('(');
                    for ordinal in 0..*count {
                        if ordinal > 0 {
                            self.out.push_str(", ");
                        }
                        weight(self, &mut at);
                    }
                    self.out.push(')');
                }
            }
        }
        self.out.push(')');
        self.over(project.over.as_ref());
        if !project.shared.is_empty() {
            let shared: Vec<&str> = project.shared.iter().map(|weight| weight.name.as_str()).collect();
            let _ = write!(self.out, " shared ({})", shared.join(", "));
        }
        if let Some(down) = &project.down {
            let _ = write!(self.out, " down ({})", down.name);
        }
        if let Some(groups) = &project.groups {
            let _ = write!(self.out, " groups {}", groups.name);
        }
        if let Some(parts) = &project.parts {
            let _ = write!(self.out, " parts {}", parts.name);
        }
        if let Some(gathered) = &project.gathered {
            let _ = write!(self.out, " gathered {}", gathered.name);
        }
        if let Some(rows) = &project.rows {
            let _ = write!(self.out, " rows {}", rows.name);
        }
        if let Some(publishes) = &project.publishes {
            let _ = write!(self.out, " publishes (result {})", publishes.result);
        }
        if !project.ordered.is_empty() {
            let ordered: Vec<&str> = project.ordered.iter().map(|weight| weight.name.as_str()).collect();
            let _ = write!(self.out, " ordered ({})", ordered.join(", "));
        }
        if !project.operands.is_empty() {
            self.out.push_str(" operand (");
            for (ordinal, operand) in project.operands.iter().enumerate() {
                if ordinal > 0 {
                    self.out.push_str(", ");
                }
                match &operand.source {
                    OperandSourceDecl::Parameter { parameter, at, within, norm } => {
                        self.out.push_str(&parameter.name);
                        if let Some(at) = at {
                            let _ = write!(self.out, " at ({})", at.name);
                        }
                        if let Some([first, count]) = within {
                            let _ = write!(self.out, " within ({}, {})", first.name, count.name);
                        }
                        self.norm(norm.as_ref());
                    }
                    OperandSourceDecl::Values(function) => {
                        let _ = write!(self.out, "values ({})", function.name);
                    }
                    OperandSourceDecl::Emitted(_) => self.out.push_str("emitted"),
                }
                if let Some(tiles) = &operand.tiles {
                    self.out.push_str(" tiles (");
                    self.expr(tiles, 0);
                    self.out.push(')');
                }
            }
            self.out.push(')');
        }
        if !project.emits.is_empty() {
            self.out.push(' ');
            self.emits(&project.emits);
        }
        self.out.push('\n');
        self.conditions(&project.guard);
        for mapping in &project.mappings {
            self.indent();
            let _ = writeln!(self.out, "restate {}", mapping.name);
        }
        for restated in &project.restated {
            self.indent();
            self.out.push_str("restate ");
            if let Some(launch) = &restated.launch {
                let _ = write!(self.out, "{} ", launch.name);
            }
            self.native_param(&restated.param);
            self.out.push('\n');
        }
    }

    fn projection(&mut self, p: &ProjectionDecl) {
        let _ = writeln!(self.out, "projection {} for {}:", p.name.name, p.target.name);
        self.level += 1;
        for term in &p.terms {
            self.indent();
            let _ = write!(self.out, "let {} = ", term.item.name.name);
            self.expr(&term.item.value, 0);
            self.variants(&term.variants);
            self.out.push('\n');
        }
        if !p.params.is_empty() {
            self.indent();
            let params = p.params.iter().map(|param| param.item.clone()).collect::<Vec<_>>();
            let variants = p.params.iter().map(|param| param.variants.clone()).collect::<Vec<_>>();
            self.native_params(&params, &variants);
        }
        for constraint in &p.constraints {
            self.indent();
            self.out.push_str("where ");
            self.expr(&constraint.item, 0);
            self.variants(&constraint.variants);
            self.out.push('\n');
        }
        for scratch in &p.scratch {
            match scratch {
                ProjectionScratchDecl::One(one) => {
                    self.indent();
                    self.native_scratch(&one.item);
                    self.variants(&one.variants);
                    self.out.push('\n');
                }
                ProjectionScratchDecl::Each(each) => {
                    self.indent();
                    self.out.push_str("each W:\n");
                    self.level += 1;
                    for one in each {
                        self.indent();
                        self.native_scratch(&one.item);
                        self.variants(&one.variants);
                        self.out.push('\n');
                    }
                    self.level -= 1;
                }
            }
        }
        for launch in &p.launches {
            self.launch(&launch.launch, &launch.variants, &launch.param_variants);
        }
        for mapping in &p.mappings {
            self.indent();
            let _ = writeln!(self.out, "mapping {}:", mapping.name.name);
            self.level += 1;
            for restated in &mapping.restated {
                self.indent();
                self.out.push_str("restate ");
                if let Some(launch) = &restated.launch {
                    let _ = write!(self.out, "{} ", launch.name);
                }
                self.native_param(&restated.param);
                self.out.push('\n');
            }
            self.level -= 1;
        }
        self.level -= 1;
    }

    fn native_default(&mut self, default: &NativeDefaultDecl) {
        match default {
            NativeDefaultDecl::Value(value) => self.expr(value, 0),
            NativeDefaultDecl::Least(condition) => {
                self.out.push_str("least where ");
                self.expr(condition, 0);
            }
            NativeDefaultDecl::Greatest(condition) => {
                self.out.push_str("greatest where ");
                self.expr(condition, 0);
            }
        }
    }

    fn native_param(&mut self, param: &NativeParamDecl) {
        if param.arithmetic {
            self.out.push_str("arithmetic ");
        }
        if param.form {
            self.out.push_str("form ");
        }
        let values = param.values.iter().map(u64::to_string).collect::<Vec<_>>().join(", ");
        let _ = write!(self.out, "{} in [{values}] default ", param.name.name);
        self.native_default(&param.default);
        if let Some(reference) = &param.reference {
            self.out.push_str(" reference ");
            self.native_default(reference);
        }
    }

    fn native_params(&mut self, params: &[NativeParamDecl], variants: &[Vec<Ident>]) {
        self.out.push_str("params (");
        let gated = params.iter().enumerate().collect::<Vec<_>>();
        self.list(&gated, |p, &(ordinal, param)| {
            p.native_param(param);
            if let Some(variants) = variants.get(ordinal) {
                p.variants(variants);
            }
        });
        self.out.push_str(")\n");
    }

    fn signature(&mut self, s: &Signature) {
        if !s.shape.is_empty() {
            self.out.push('[');
            self.names(&s.shape);
            self.out.push(']');
        }
        self.out.push('(');
        self.list(&s.params, |p, param| {
            let _ = write!(p.out, "{}: ", param.name.name);
            p.ty(&param.ty);
        });
        self.out.push(')');
        if let Some(result) = &s.result {
            self.out.push_str(" -> ");
            self.ty(result);
        }
    }

    fn predicates(&mut self, predicates: &[Expr]) {
        for (i, predicate) in predicates.iter().enumerate() {
            self.out.push_str(if i == 0 { " where " } else { " and " });
            self.expr(predicate, binary_bp(BinaryOp::And));
        }
    }

    fn requires(&mut self, capabilities: &[CapabilityPath]) {
        if capabilities.is_empty() {
            return;
        }
        self.out.push_str(" requires ");
        self.list(capabilities, |p, capability| {
            let _ = write!(
                p.out,
                "{}.{}",
                capability.backend.name, capability.capability.name
            );
        });
    }

    fn ty(&mut self, ty: &TypeExpr) {
        match &ty.kind {
            TypeKind::Scalar(name) => self.out.push_str(&name.name),
            TypeKind::Index(bound) => {
                self.out.push_str("index[");
                self.expr(bound, 0);
                self.out.push(']');
            }
            TypeKind::Range(bound) => {
                self.out.push_str("range[");
                self.expr(bound, 0);
                self.out.push(']');
            }
            TypeKind::Shaped { head, shape, elem } => {
                match head {
                    ShapedHead::Tensor => self.out.push_str("tensor"),
                    ShapedHead::SharedTensor => self.out.push_str("&tensor"),
                    ShapedHead::MutTensor => self.out.push_str("&mut tensor"),
                    ShapedHead::HostTensor { write: false } => self.out.push_str("&host tensor"),
                    ShapedHead::HostTensor { write: true } => self.out.push_str("&host mut tensor"),
                    ShapedHead::AwaitTensor { write: false } => self.out.push_str("&await tensor"),
                    ShapedHead::AwaitTensor { write: true } => {
                        self.out.push_str("&await mut tensor")
                    }
                    ShapedHead::SlabTensor {
                        write,
                        rows_per_slab,
                    } => {
                        self.out.push_str("&slab");
                        if let Some(rows) = rows_per_slab {
                            let _ = write!(self.out, "({})", rows.name);
                        }
                        self.out.push_str(if *write { " mut tensor" } else { " tensor" });
                    }
                }
                self.shape_and_elem(shape, elem);
            }
            TypeKind::Tuple(items) => {
                self.out.push('(');
                self.list(items, |p, item| p.ty(item));
                self.out.push(')');
            }
            TypeKind::Void => self.out.push_str("void"),
        }
    }

    fn shape_and_elem(&mut self, shape: &[Expr], elem: &Ident) {
        self.out.push('[');
        self.list(shape, |p, e| p.expr(e, 0));
        let _ = write!(self.out, "] {}", elem.name);
    }

    // ---- statements ----

    fn block(&mut self, block: &Block) {
        self.level += 1;
        for stmt in &block.stmts {
            self.indent();
            self.stmt(stmt);
        }
        self.level -= 1;
    }

    /// After `:`; the header's indentation is already written.
    fn suite(&mut self, block: &Block) {
        self.out.push_str(":\n");
        self.block(block);
    }

    fn pattern(&mut self, pattern: &Pattern) {
        match pattern {
            Pattern::Name(name) => self.out.push_str(&name.name),
            Pattern::Tuple(items) => {
                self.out.push('(');
                self.list(items, |p, item| p.pattern(item));
                self.out.push(')');
            }
        }
    }

    /// A trailing expression value.
    fn value(&mut self, value: &Expr) {
        self.expr(value, 0);
        self.out.push('\n');
    }

    fn values(&mut self, keyword: &str, values: &[Expr]) {
        self.out.push_str(keyword);
        if !values.is_empty() {
            self.out.push(' ');
        }
        self.list(values, |p, v| p.expr(v, 0));
        self.out.push('\n');
    }

    fn stmt(&mut self, stmt: &Stmt) {
        match &stmt.kind {
            StmtKind::Let {
                mutable,
                pattern,
                value,
            } => {
                self.out
                    .push_str(if *mutable { "let mut " } else { "let " });
                self.pattern(pattern);
                self.out.push_str(" = ");
                self.value(value);
            }
            StmtKind::Assign { target, op, value } => {
                self.expr(target, 0);
                let _ = write!(self.out, " {} ", op.text());
                self.value(value);
            }
            StmtKind::For {
                parallel,
                targets,
                iter,
                body,
            } => {
                self.out
                    .push_str(if *parallel { "parallel for " } else { "for " });
                self.names(targets);
                self.out.push_str(" in ");
                self.expr(iter, 0);
                self.suite(body);
            }
            StmtKind::If { cond, then, els } => self.if_stmt(cond, then, els.as_ref()),
            StmtKind::Return(values) => self.values("return", values),
            StmtKind::Expr(e) => self.value(e),
        }
    }

    /// An `else` block holding exactly one `if` prints as `else if`.
    fn if_stmt(&mut self, cond: &Expr, then: &Block, els: Option<&Block>) {
        self.out.push_str("if ");
        self.expr(cond, 0);
        self.suite(then);
        let Some(els) = els else { return };
        self.indent();
        match els.stmts.as_slice() {
            [
                Stmt {
                    kind: StmtKind::If { cond, then, els },
                    ..
                },
            ] => {
                self.out.push_str("else ");
                self.if_stmt(cond, then, els.as_ref());
            }
            _ => {
                self.out.push_str("else");
                self.suite(els);
            }
        }
    }

    // ---- expressions ----

    fn float(&mut self, v: f64) {
        let magnitude = v.abs();
        let _ = if v != 0.0 && !(1e-4..1e16).contains(&magnitude) {
            write!(self.out, "{v:e}")
        } else if v.fract() == 0.0 {
            write!(self.out, "{v:.1}")
        } else {
            write!(self.out, "{v}")
        };
    }

    /// `min_bp` is the binding power of the enclosing operator; parenthesize when ours is not higher.
    fn expr(&mut self, e: &Expr, min_bp: u8) {
        match &e.kind {
            ExprKind::Int(v) => {
                let _ = write!(self.out, "{v}");
            }
            ExprKind::Float(v) => self.float(*v),
            ExprKind::Inf => self.out.push_str("inf"),
            ExprKind::Bool(b) => self.out.push_str(if *b { "true" } else { "false" }),
            ExprKind::Name(n) => self.out.push_str(&n.name),
            ExprKind::Tuple(items) => {
                self.out.push('(');
                self.list(items, |p, item| p.expr(item, 0));
                if items.len() == 1 {
                    self.out.push(',');
                }
                self.out.push(')');
            }
            ExprKind::Range { lo, hi } => {
                let paren = RANGE_BP <= min_bp;
                if paren {
                    self.out.push('(');
                }
                self.expr(lo, RANGE_BP);
                self.out.push_str("..");
                self.expr(hi, RANGE_BP);
                if paren {
                    self.out.push(')');
                }
            }
            ExprKind::Tensor { shape, elem } => {
                self.out.push_str("tensor");
                self.shape_and_elem(shape, elem);
            }
            ExprKind::Call {
                callee,
                bindings,
                args,
            } => {
                self.expr(callee, UNARY_BP);
                if !bindings.is_empty() {
                    self.out.push('[');
                    self.list(bindings, |p, (param, value)| {
                        let _ = write!(p.out, "{} = ", param.name);
                        p.expr(value, 0);
                    });
                    self.out.push(']');
                }
                self.out.push('(');
                self.list(args, |p, arg| {
                    if let Some(name) = &arg.name {
                        let _ = write!(p.out, "{}=", name.name);
                    }
                    p.expr(&arg.value, 0);
                });
                self.out.push(')');
            }
            ExprKind::Index { base, indices } => {
                self.expr(base, UNARY_BP);
                self.out.push('[');
                self.list(indices, |p, index| match index {
                    Index::Expr(e) => p.expr(e, 0),
                    Index::Slice { start, end } => {
                        if let Some(start) = start {
                            p.expr(start, 0);
                        }
                        p.out.push(':');
                        if let Some(end) = end {
                            p.expr(end, 0);
                        }
                    }
                });
                self.out.push(']');
            }
            ExprKind::Attr { base, name } => {
                self.expr(base, UNARY_BP);
                let _ = write!(self.out, ".{}", name.name);
            }
            ExprKind::Unary { op, expr } => {
                let bp = if *op == UnaryOp::Not {
                    NOT_BP
                } else {
                    UNARY_BP
                };
                let paren = bp <= min_bp;
                if paren {
                    self.out.push('(');
                }
                self.out.push_str(op.text());
                self.expr(expr, bp - 1);
                if paren {
                    self.out.push(')');
                }
            }
            ExprKind::Binary { op, lhs, rhs } => {
                let bp = binary_bp(*op);
                let paren = bp <= min_bp;
                if paren {
                    self.out.push('(');
                }
                self.expr(lhs, bp - 1);
                let _ = write!(self.out, " {} ", op.text());
                self.expr(rhs, bp);
                if paren {
                    self.out.push(')');
                }
            }
        }
    }
}
