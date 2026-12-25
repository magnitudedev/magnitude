#pragma once

#include "lexer.h"
#include "value.h"

#include <cassert>
#include <ctime>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#define JJ_DEBUG(msg, ...)  do { if (g_jinja_debug) printf("%s:%-3d : " msg "\n", FILENAME, __LINE__, __VA_ARGS__); } while (0)

extern bool g_jinja_debug;

namespace jinja {

struct statement;
using statement_ptr = std::unique_ptr<statement>;
using statements = std::vector<statement_ptr>;

// Helpers for dynamic casting and type checking
template<typename T>
struct extract_pointee_unique {
    using type = T;
};
template<typename U>
struct extract_pointee_unique<std::unique_ptr<U>> {
    using type = U;
};
template<typename T>
bool is_stmt(const statement_ptr & ptr) {
    return dynamic_cast<const T*>(ptr.get()) != nullptr;
}
template<typename T>
T * cast_stmt(statement_ptr & ptr) {
    return dynamic_cast<T*>(ptr.get());
}
template<typename T>
const T * cast_stmt(const statement_ptr & ptr) {
    return dynamic_cast<const T*>(ptr.get());
}
// End Helpers


// not thread-safe
void enable_debug(bool enable);

// for visiting AST nodes
// function signature: void(bool is_leaf, statement * node, pair of <label, children>)
using visitor_pair = std::pair<std::string, std::vector<statement *>>;
using visitor_fn = std::function<void(bool, statement *, std::vector<visitor_pair>)>;

struct exec_state {
    size_t depth = 0;
    size_t steps = 0;
    size_t max_depth = JINJA_RECURSIVE_LIMIT;
    size_t max_steps = JINJA_DEFAULT_MAX_STEPS;
    size_t max_output_bytes = JINJA_DEFAULT_MAX_OUTPUT_BYTES;
    size_t max_collection_size = JINJA_DEFAULT_MAX_COLLECTION_SIZE;
    bool fixed_max_steps = false;

    void set_fixed_max_steps(size_t limit) {
        max_steps = limit;
        fixed_max_steps = true;
    }

    // Scale step budget with input size so legitimate quadratic message scans
    // (e.g. tool-call lookup over long agent histories) succeed, while tiny or
    // crafted inputs remain tightly bounded and runaway loops still hit a hard ceiling.
    void scale_step_budget(size_t max_array_len, size_t total_nodes) {
        if (fixed_max_steps) {
            return;
        }
        uint64_t quad = 0;
        if (max_array_len > 0) {
            const uint64_t n = static_cast<uint64_t>(max_array_len);
            if (n > JINJA_MAX_STEPS_CEILING / 64 / n) {
                quad = JINJA_MAX_STEPS_CEILING;
            } else {
                quad = 64ULL * n * n;
            }
        }
        uint64_t linear = 0;
        if (total_nodes > 0) {
            const uint64_t k = static_cast<uint64_t>(total_nodes);
            if (k > JINJA_MAX_STEPS_CEILING / 128) {
                linear = JINJA_MAX_STEPS_CEILING;
            } else {
                linear = 128ULL * k;
            }
        }
        uint64_t budget = static_cast<uint64_t>(JINJA_DEFAULT_MAX_STEPS);
        if (quad >= JINJA_MAX_STEPS_CEILING - budget) {
            budget = JINJA_MAX_STEPS_CEILING;
        } else {
            budget += quad;
        }
        if (linear >= JINJA_MAX_STEPS_CEILING - budget) {
            budget = JINJA_MAX_STEPS_CEILING;
        } else {
            budget += linear;
        }
        if (budget > max_steps) {
            max_steps = static_cast<size_t>(budget);
        }
    }

    void check_step(size_t cost = 1) {
        if (cost > max_steps || steps > max_steps - cost) {
            throw std::runtime_error("template execution exceeded step limit (" + std::to_string(max_steps) + ")");
        }
        steps += cost;
    }
    void check_output_bytes(size_t bytes) const {
        if (bytes > max_output_bytes) {
            throw std::runtime_error("template output exceeded byte limit (" + std::to_string(max_output_bytes) + ")");
        }
    }
    void check_collection_size(size_t count) const {
        if (count > max_collection_size) {
            throw std::runtime_error("template collection exceeded size limit (" + std::to_string(max_collection_size) + ")");
        }
    }
};

// Lazy state for a `for` loop's `loop` variable, materialized only if the body reads `loop`.
struct active_loop_state {
    const std::vector<value> * items = nullptr;
    size_t index = 0;
    value materialized;

    value & materialize() {
        if (!materialized) {
            auto loop_obj = mk_val<value_object>();
            loop_obj->has_builtins = false; // loop object has no builtins
            const size_t len = items->size();
            loop_obj->insert("index", mk_val<value_int>(index + 1));
            loop_obj->insert("index0", mk_val<value_int>(index));
            loop_obj->insert("revindex", mk_val<value_int>(len - index));
            loop_obj->insert("revindex0", mk_val<value_int>(len - index - 1));
            loop_obj->insert("first", mk_val<value_bool>(index == 0));
            loop_obj->insert("last", mk_val<value_bool>(index == len - 1));
            loop_obj->insert("length", mk_val<value_int>(len));
            loop_obj->insert("previtem", index > 0 ? (*items)[index - 1] : mk_val<value_undefined>("previtem"));
            loop_obj->insert("nextitem", index < len - 1 ? (*items)[index + 1] : mk_val<value_undefined>("nextitem"));
            materialized = std::move(loop_obj);
        }
        return materialized;
    }
};

struct context {
    std::shared_ptr<std::string> src; // for debugging; use shared_ptr to avoid copying on scope creation
    std::shared_ptr<exec_state> state; // shared across child/macro/caller scopes for unified depth & budget limits
    std::time_t current_time; // for functions that need current time

    bool is_get_stats = false; // whether to collect stats

    visitor_fn visitor;

    // src is optional, used for error reporting
    context(std::string src = "")
        : src(std::make_shared<std::string>(std::move(src))),
          state(std::make_shared<exec_state>()) {
        env.reserve(16);
        auto v_true  = mk_val<value_bool>(true);
        auto v_false = mk_val<value_bool>(false);
        auto v_none  = mk_val<value_none>();
        env.emplace("true",  v_true);
        env.emplace("True",  std::move(v_true));
        env.emplace("false", v_false);
        env.emplace("False", std::move(v_false));
        env.emplace("none",  v_none);
        env.emplace("None",  std::move(v_none));
        current_time = std::time(nullptr);
    }
    ~context() = default;

    context(const context & parent)
        : src(parent.src),
          state(parent.state),
          current_time(parent.current_time),
          is_get_stats(parent.is_get_stats),
          env(parent.env) {
        if (parent.active_loop && !parent.active_loop_shadowed) {
            env["loop"] = parent.active_loop->materialize();
        }
    }

    value * find_val(const std::string & name) {
        if (active_loop && !active_loop_shadowed && name == "loop") {
            return &active_loop->materialize();
        }
        auto it = env.find(name);
        return it == env.end() ? nullptr : &it->second;
    }

    value get_val(const std::string & name) {
        if (active_loop && !active_loop_shadowed && name == "loop") {
            return active_loop->materialize();
        }
        auto it = env.find(name);
        return it == env.end() ? mk_val<value_undefined>(name) : it->second;
    }

    void set_val(const std::string & name, const value & val) {
        if (active_loop && name == "loop") {
            active_loop_shadowed = true;
        }
        if (iteration_assignments) {
            auto it = env.find(name);
            iteration_assignments->emplace_back(name, it != env.end() ? it->second : nullptr);
            if (it != env.end()) {
                it->second = val;
            } else {
                env.emplace(name, val);
            }
        } else {
            env[name] = val;
        }
    }

    value save_env_binding(const std::string & name) const {
        auto it = env.find(name);
        return it != env.end() ? it->second : nullptr;
    }

    void restore_env_binding(const std::string & name, value prev) {
        if (prev) {
            env[name] = std::move(prev);
        } else {
            env.erase(name);
        }
    }

    // Active `for` loop state for lazy `loop` object creation. Null outside a loop body;
    // a copied context materializes `loop` into its own `env` and starts with null.
    mutable active_loop_state * active_loop = nullptr;
    bool active_loop_shadowed = false;

    // Each assignment made while a loop iteration runs, with the value its name had (null when it
    // had none), so the iteration's scope ends with it: Jinja gives every iteration of a loop body
    // its own scope. Null outside a loop body; a copied context starts outside one.
    std::vector<std::pair<std::string, value>> * iteration_assignments = nullptr;

    // Undo the iteration's assignments, latest first.
    void end_iteration() {
        for (auto it = iteration_assignments->rbegin(); it != iteration_assignments->rend(); ++it) {
            if (it->second) {
                env[it->first] = std::move(it->second);
            } else {
                env.erase(it->first);
            }
        }
        iteration_assignments->clear();
    }

    void print_vars() const {
        auto obj = mk_val<value_object>();
        for (const auto & pair : env) {
            obj->insert(pair.first, pair.second);
        }
        if (active_loop && !active_loop_shadowed) {
            obj->insert("loop", active_loop->materialize());
        }
        printf("Context Variables:\n%s\n", value_to_json(obj, 2).c_str());
    }

private:
    std::unordered_map<std::string, value> env;
};

// utils for visiting AST nodes
static std::vector<statement *> stmts_to_ptr(const statements & stmts) {
    std::vector<statement *> children;
    for (const auto & stmt : stmts) {
        children.push_back(stmt.get());
    }
    return children;
}

/**
 * Base class for all nodes in the AST.
 */
struct statement {
    size_t pos; // position in source, for debugging
    virtual ~statement() = default;
    virtual std::string type() const { return "Statement"; }
    virtual void visit(context & ctx) { ctx.visitor(true, this, {}); }

    // execute_impl must be overridden by derived classes
    virtual value execute_impl(context &) { throw_exec_error(); }
    // execute is the public method to execute a statement with error handling
    value execute(context &);

private:
    [[noreturn]] void throw_exec_error() const {
        throw std::runtime_error("cannot exec " + type());
    }
};

// Type Checking Utilities

template<typename T>
static void chk_type(const statement_ptr & ptr) {
    if (!ptr) return; // Allow null for optional fields
    if (dynamic_cast<T *>(ptr.get()) == nullptr) {
        throw std::runtime_error("Unexpected AST node type: " + ptr->type());
    }
}

template<typename T, typename U>
static void chk_type(const statement_ptr & ptr) {
    if (!ptr) return;
    if (dynamic_cast<T *>(ptr.get()) == nullptr && dynamic_cast<U *>(ptr.get()) == nullptr) {
        throw std::runtime_error("Unexpected AST node type: " + ptr->type());
    }
}

// Base Types

/**
 * Expressions will result in a value at runtime (unlike statements).
 */
struct expression : public statement {
    std::string type() const override { return "Expression"; }
};

// Statements

struct program : public statement {
    statements body;

    program() = default;
    explicit program(statements && body) : body(std::move(body)) {}
    std::string type() const override { return "Program"; }
    [[noreturn]] value execute_impl(context &) override {
        throw std::runtime_error("Cannot execute program directly, use jinja::runtime instead");
    }
};

struct if_statement : public statement {
    statement_ptr test;
    statements body;
    statements alternate;

    if_statement(statement_ptr && test, statements && body, statements && alternate)
        : test(std::move(test)), body(std::move(body)), alternate(std::move(alternate)) {
        chk_type<expression>(this->test);
    }

    std::string type() const override { return "If"; }
    value execute_impl(context & ctx) override;
    void visit(context & ctx) override {
        ctx.visitor(false, this, {
            {"test", {test.get()}},
            {"body", stmts_to_ptr(body)},
            {"alternate", stmts_to_ptr(alternate)}
        });
    }
};

struct identifier;
struct tuple_literal;

/**
 * Loop over each item in a sequence
 * https://jinja.palletsprojects.com/en/3.0.x/templates/#for
 */
struct for_statement : public statement {
    statement_ptr loopvar; // Identifier | TupleLiteral
    statement_ptr iterable;
    statements body;
    statements default_block; // if no iteration took place

    for_statement(statement_ptr && loopvar, statement_ptr && iterable, statements && body, statements && default_block)
        : loopvar(std::move(loopvar)), iterable(std::move(iterable)),
          body(std::move(body)), default_block(std::move(default_block)) {
        chk_type<identifier, tuple_literal>(this->loopvar);
        chk_type<expression>(this->iterable);
    }

    std::string type() const override { return "For"; }
    value execute_impl(context & ctx) override;
    void visit(context & ctx) override {
        ctx.visitor(false, this, {
            {"loopvar", {loopvar.get()}},
            {"iterable", {iterable.get()}},
            {"body", stmts_to_ptr(body)},
            {"default_block", stmts_to_ptr(default_block)}
        });
    }
};

struct break_statement : public statement {
    std::string type() const override { return "Break"; }

    struct signal : public std::exception {
        const char* what() const noexcept override {
            return "Break statement executed";
        }
    };

    [[noreturn]] value execute_impl(context &) override {
        throw break_statement::signal();
    }
};

struct continue_statement : public statement {
    std::string type() const override { return "Continue"; }

    struct signal : public std::exception {
        const char* what() const noexcept override {
            return "Continue statement executed";
        }
    };

    [[noreturn]] value execute_impl(context &) override {
        throw continue_statement::signal();
    }
};

// do nothing
struct noop_statement : public statement {
    std::string type() const override { return "Noop"; }
    value execute_impl(context &) override {
        return mk_val<value_undefined>();
    }
};

// evaluate an expression for its side effects without emitting output (`{% do ... %}`)
struct do_statement : public statement {
    statement_ptr expr;

    explicit do_statement(statement_ptr && expr) : expr(std::move(expr)) {
        chk_type<expression>(this->expr);
    }
    std::string type() const override { return "Do"; }
    value execute_impl(context & ctx) override {
        expr->execute(ctx);
        return mk_val<value_undefined>();
    }
    void visit(context & ctx) override {
        ctx.visitor(false, this, {
            {"expr", {expr.get()}}
        });
    }
};

struct set_statement : public statement {
    statement_ptr assignee;
    statement_ptr val;
    statements body;

    set_statement(statement_ptr && assignee, statement_ptr && value, statements && body)
        : assignee(std::move(assignee)), val(std::move(value)), body(std::move(body)) {
        chk_type<expression>(this->assignee);
        chk_type<expression>(this->val);
    }

    std::string type() const override { return "Set"; }
    value execute_impl(context & ctx) override;
    void visit(context & ctx) override {
        ctx.visitor(false, this, {
            {"assignee", {assignee.get()}},
            {"value", {val.get()}},
            {"body", stmts_to_ptr(body)}
        });
    }
};

struct macro_statement : public statement {
    statement_ptr name;
    statements args;
    statements body;

    macro_statement(statement_ptr && name, statements && args, statements && body)
        : name(std::move(name)), args(std::move(args)), body(std::move(body)) {
        chk_type<identifier>(this->name);
        for (const auto& arg : this->args) chk_type<expression>(arg);
    }

    std::string type() const override { return "Macro"; }
    value execute_impl(context & ctx) override;
    void visit(context & ctx) override {
        ctx.visitor(false, this, {
            {"name", {name.get()}},
            {"args", stmts_to_ptr(args)},
            {"body", stmts_to_ptr(body)}
        });
    }
};

struct comment_statement : public statement {
    std::string val;
    explicit comment_statement(const std::string & v) : val(v) {}
    std::string type() const override { return "Comment"; }
    value execute_impl(context &) override {
        return mk_val<value_undefined>();
    }
};

// Expressions

// Represents an omitted expression in a computed member, e.g. `a[]`.
struct blank_expression : public expression {
    std::string type() const override { return "BlankExpression"; }
    value execute_impl(context &) override {
        return mk_val<value_undefined>();
    }
};

struct member_expression : public expression {
    statement_ptr object;
    statement_ptr property;
    bool computed; // true if obj[expr] and false if obj.prop

    member_expression(statement_ptr && object, statement_ptr && property, bool computed)
        : object(std::move(object)), property(std::move(property)), computed(computed) {
        chk_type<expression>(this->object);
        chk_type<expression>(this->property);
    }
    std::string type() const override { return "MemberExpression"; }
    value execute_impl(context & ctx) override;
    void visit(context & ctx) override {
        ctx.visitor(false, this, {
            {"object", {object.get()}},
            {"property", {property.get()}}
        });
    }
};

struct call_expression : public expression {
    statement_ptr callee;
    statements args;

    call_expression(statement_ptr && callee, statements && args)
        : callee(std::move(callee)), args(std::move(args)) {
        chk_type<expression>(this->callee);
        for (const auto& arg : this->args) chk_type<expression>(arg);
    }
    std::string type() const override { return "CallExpression"; }
    value execute_impl(context & ctx) override;
    void visit(context & ctx) override {
        ctx.visitor(false, this, {
            {"callee", {callee.get()}},
            {"args", stmts_to_ptr(args)}
        });
    }
};

/**
 * Represents a user-defined variable or symbol in the template.
 */
struct identifier : public expression {
    std::string val;
    explicit identifier(const std::string & val) : val(val) {}
    std::string type() const override { return "Identifier"; }
    value execute_impl(context & ctx) override;
};

// Literals

struct integer_literal : public expression {
    int64_t val;
    explicit integer_literal(int64_t val) : val(val) {}
    std::string type() const override { return "IntegerLiteral"; }
    value execute_impl(context &) override {
        return mk_val<value_int>(val);
    }
};

struct float_literal : public expression {
    double val;
    explicit float_literal(double val) : val(val) {}
    std::string type() const override { return "FloatLiteral"; }
    value execute_impl(context &) override {
        return mk_val<value_float>(val);
    }
};

struct string_literal : public expression {
    std::string val;
    explicit string_literal(const std::string & val) : val(val) {}
    std::string type() const override { return "StringLiteral"; }
    value execute_impl(context &) override {
        return mk_val<value_string>(val);
    }
};

struct array_literal : public expression {
    statements val;
    explicit array_literal(statements && val) : val(std::move(val)) {
        for (const auto& item : this->val) chk_type<expression>(item);
    }
    std::string type() const override { return "ArrayLiteral"; }
    value execute_impl(context & ctx) override {
        auto arr = mk_val<value_array>();
        for (const auto & item_stmt : val) {
            arr->push_back(item_stmt->execute(ctx));
        }
        return arr;
    }
};

struct tuple_literal : public expression {
    statements val;
    explicit tuple_literal(statements && val) : val(std::move(val)) {
        for (const auto& item : this->val) chk_type<expression>(item);
    }
    std::string type() const override { return "TupleLiteral"; }
    value execute_impl(context & ctx) override {
        auto arr = mk_val<value_array>();
        for (const auto & item_stmt : val) {
            arr->push_back(item_stmt->execute(ctx));
        }
        return mk_val<value_tuple>(std::move(arr->as_array()));
    }
};

struct object_literal : public expression {
    std::vector<std::pair<statement_ptr, statement_ptr>> val;
    explicit object_literal(std::vector<std::pair<statement_ptr, statement_ptr>> && val)
        : val(std::move(val)) {
        for (const auto & pair : this->val) {
            chk_type<expression>(pair.first);
            chk_type<expression>(pair.second);
        }
    }
    std::string type() const override { return "ObjectLiteral"; }
    value execute_impl(context & ctx) override;
};

// Complex Expressions

/**
 * An operation with two sides, separated by an operator.
 * Note: Either side can be a Complex Expression, with order
 * of operations being determined by the operator.
 */
struct binary_expression : public expression {
    token op;
    statement_ptr left;
    statement_ptr right;

    binary_expression(token op, statement_ptr && left, statement_ptr && right)
        : op(std::move(op)), left(std::move(left)), right(std::move(right)) {
        chk_type<expression>(this->left);
        chk_type<expression>(this->right);
    }
    std::string type() const override { return "BinaryExpression"; }
    value execute_impl(context & ctx) override;
    void visit(context & ctx) override {
        ctx.visitor(false, this, {
            {"left", {left.get()}},
            {"right", {right.get()}}
        });
    }
};

/**
 * An operation with two sides, separated by the | operator.
 * Operator precedence: https://github.com/pallets/jinja/issues/379#issuecomment-168076202
 */
struct filter_expression : public expression {
    // either an expression or a value is allowed
    statement_ptr operand;
    value_string val; // will be set by filter_statement

    statement_ptr filter;

    filter_expression(statement_ptr && operand, statement_ptr && filter)
        : operand(std::move(operand)), filter(std::move(filter)) {
        chk_type<expression>(this->operand);
        chk_type<identifier, call_expression>(this->filter);
    }

    filter_expression(value_string && val, statement_ptr && filter)
        : val(std::move(val)), filter(std::move(filter)) {
        chk_type<identifier, call_expression>(this->filter);
    }

    std::string type() const override { return "FilterExpression"; }
    value execute_impl(context & ctx) override;
    void visit(context & ctx) override {
        ctx.visitor(false, this, {
            {"operand", {operand.get()}},
            {"filter", {filter.get()}}
        });
    }
};

struct filter_statement : public statement {
    statement_ptr filter;
    statements body;

    filter_statement(statement_ptr && filter, statements && body)
        : filter(std::move(filter)), body(std::move(body)) {
        chk_type<identifier, call_expression>(this->filter);
    }
    std::string type() const override { return "FilterStatement"; }
    value execute_impl(context & ctx) override;
    void visit(context & ctx) override {
        ctx.visitor(false, this, {
            {"filter", {filter.get()}},
            {"body", stmts_to_ptr(body)}
        });
    }
};

/**
 * An operation which filters a sequence of objects by applying a test to each object,
 * and only selecting the objects with the test succeeding.
 *
 * It may also be used as a shortcut for a ternary operator.
 */
struct select_expression : public expression {
    statement_ptr lhs;
    statement_ptr test;

    select_expression(statement_ptr && lhs, statement_ptr && test)
        : lhs(std::move(lhs)), test(std::move(test)) {
        chk_type<expression>(this->lhs);
        chk_type<expression>(this->test);
    }
    std::string type() const override { return "SelectExpression"; }
    value execute_impl(context & ctx) override {
        auto predicate = test->execute(ctx);
        if (!predicate->as_bool()) {
            return mk_val<value_undefined>();
        }
        return lhs->execute(ctx);
    }
    void visit(context & ctx) override {
        ctx.visitor(false, this, {
            {"lhs", {lhs.get()}},
            {"test", {test.get()}}
        });
    }
};

/**
 * An operation with two sides, separated by the "is" operator.
 * NOTE: "value is something" translates to function call "test_is_something(value)"
 */
struct test_expression : public expression {
    statement_ptr operand;
    bool negate;
    statement_ptr test;

    test_expression(statement_ptr && operand, bool negate, statement_ptr && test)
        : operand(std::move(operand)), negate(negate), test(std::move(test)) {
        chk_type<expression>(this->operand);
        chk_type<identifier, call_expression>(this->test);
    }
    std::string type() const override { return "TestExpression"; }
    value execute_impl(context & ctx) override;
    void visit(context & ctx) override {
        ctx.visitor(false, this, {
            {"operand", {operand.get()}},
            {"test", {test.get()}}
        });
    }
};

/**
 * An operation with one side (operator on the left).
 */
struct unary_expression : public expression {
    token op;
    statement_ptr argument;

    unary_expression(token op, statement_ptr && argument)
        : op(std::move(op)), argument(std::move(argument)) {
        chk_type<expression>(this->argument);
    }
    std::string type() const override { return "UnaryExpression"; }
    value execute_impl(context & ctx) override;
    void visit(context & ctx) override {
        ctx.visitor(false, this, {
            {"argument", {argument.get()}}
        });
    }
};

struct slice_expression : public expression {
    statement_ptr start_expr;
    statement_ptr stop_expr;
    statement_ptr step_expr;

    slice_expression(statement_ptr && start_expr, statement_ptr && stop_expr, statement_ptr && step_expr)
        : start_expr(std::move(start_expr)), stop_expr(std::move(stop_expr)), step_expr(std::move(step_expr)) {
        chk_type<expression>(this->start_expr);
        chk_type<expression>(this->stop_expr);
        chk_type<expression>(this->step_expr);
    }
    std::string type() const override { return "SliceExpression"; }
    [[noreturn]] value execute_impl(context &) override {
        throw std::runtime_error("must be handled by MemberExpression");
    }
    void visit(context & ctx) override {
        ctx.visitor(false, this, {
            {"start_expr", {start_expr.get()}},
            {"stop_expr", {stop_expr.get()}},
            {"step_expr", {step_expr.get()}}
        });
    }
};

struct keyword_argument_expression : public expression {
    statement_ptr key;
    statement_ptr val;

    keyword_argument_expression(statement_ptr && key, statement_ptr && val)
        : key(std::move(key)), val(std::move(val)) {
        chk_type<identifier>(this->key);
        chk_type<expression>(this->val);
    }
    std::string type() const override { return "KeywordArgumentExpression"; }
    value execute_impl(context & ctx) override;
    void visit(context & ctx) override {
        ctx.visitor(false, this, {
            {"key", {key.get()}},
            {"val", {val.get()}}
        });
    }
};

struct spread_expression : public expression {
    statement_ptr argument;
    bool is_kwargs = false;
    explicit spread_expression(statement_ptr && argument, bool is_kwargs = false)
        : argument(std::move(argument)), is_kwargs(is_kwargs) {
        chk_type<expression>(this->argument);
    }
    std::string type() const override { return is_kwargs ? "KwargsSpreadExpression" : "SpreadExpression"; }
    void visit(context & ctx) override {
        ctx.visitor(false, this, {
            {"argument", {argument.get()}}
        });
    }
};

struct call_statement : public statement {
    statement_ptr call;
    statements caller_args;
    statements body;

    call_statement(statement_ptr && call, statements && caller_args, statements && body)
        : call(std::move(call)), caller_args(std::move(caller_args)), body(std::move(body)) {
        chk_type<call_expression>(this->call);
        for (const auto & arg : this->caller_args) chk_type<expression>(arg);
    }
    std::string type() const override { return "CallStatement"; }
    value execute_impl(context & ctx) override;
    void visit(context & ctx) override {
        ctx.visitor(false, this, {
            {"call", {call.get()}},
            {"caller_args", stmts_to_ptr(caller_args)},
            {"body", stmts_to_ptr(body)}
        });
    }
};

struct ternary_expression : public expression {
    statement_ptr condition;
    statement_ptr true_expr;
    statement_ptr false_expr;

    ternary_expression(statement_ptr && condition, statement_ptr && true_expr, statement_ptr && false_expr)
        : condition(std::move(condition)), true_expr(std::move(true_expr)), false_expr(std::move(false_expr)) {
        chk_type<expression>(this->condition);
        chk_type<expression>(this->true_expr);
        chk_type<expression>(this->false_expr);
    }
    std::string type() const override { return "Ternary"; }
    value execute_impl(context & ctx) override {
        value cond_val = condition->execute(ctx);
        if (cond_val->as_bool()) {
            return true_expr->execute(ctx);
        } else {
            return false_expr->execute(ctx);
        }
    }
    void visit(context & ctx) override {
        ctx.visitor(false, this, {
            {"condition", {condition.get()}},
            {"true_expr", {true_expr.get()}},
            {"false_expr", {false_expr.get()}}
        });
    }
};

struct raised_exception : public std::exception {
    std::string message;
    raised_exception(const std::string & msg) : message(msg) {}
    const char* what() const noexcept override {
        return message.c_str();
    }
};

// Used to rethrow exceptions with modified messages
struct rethrown_exception : public std::exception {
    std::string message;
    rethrown_exception(const std::string & msg) : message(msg) {}
    const char* what() const noexcept override {
        return message.c_str();
    }
};

//////////////////////

static void gather_string_parts_recursive(const value & val, value_string & parts, size_t & total_bytes, size_t max_bytes, int depth = 0) {
    if (depth > JINJA_RECURSIVE_LIMIT) {
        throw std::runtime_error("maximum recursion depth exceeded");
    }
    // TODO: probably allow print value_none as "None" string? currently this breaks some templates
    if (is_val<value_string>(val)) {
        const auto & str_val = cast_val<value_string>(val)->val_str;
        const size_t add = str_val.length();
        if (add > max_bytes || total_bytes > max_bytes - add) {
            throw std::runtime_error("template output exceeded byte limit (" + std::to_string(max_bytes) + ")");
        }
        total_bytes += add;
        parts->val_str.append(str_val);
    } else if (is_val<value_int>(val) || is_val<value_float>(val) || is_val<value_bool>(val)) {
        std::string str_val = val->as_string().str();
        const size_t add = str_val.size();
        if (add > max_bytes || total_bytes > max_bytes - add) {
            throw std::runtime_error("template output exceeded byte limit (" + std::to_string(max_bytes) + ")");
        }
        total_bytes += add;
        parts->val_str.append(str_val);
    } else if (is_val<value_array>(val)) {
        const auto & items = cast_val<value_array>(val)->as_array();
        for (const auto & item : items) {
            gather_string_parts_recursive(item, parts, total_bytes, max_bytes, depth + 1);
        }
    }
}

static void gather_string_parts_recursive(const value & val, value_string & parts) {
    size_t total_bytes = parts->val_str.length();
    gather_string_parts_recursive(val, parts, total_bytes, JINJA_DEFAULT_MAX_OUTPUT_BYTES, 0);
}

static std::string render_string_parts(const value_string & parts) {
    std::ostringstream oss;
    for (const auto & part : parts->val_str.parts) {
        oss << part.val;
    }
    return oss.str();
}

struct runtime {
    context & ctx;
    explicit runtime(context & ctx) : ctx(ctx) {}

    value_array execute(const program & prog) {
        value_array results = mk_val<value_array>();
        for (const auto & stmt : prog.body) {
            value res = stmt->execute(ctx);
            results->push_back(std::move(res));
        }
        return results;
    }

    static value_string gather_string_parts(const value & val, size_t max_bytes = JINJA_DEFAULT_MAX_OUTPUT_BYTES) {
        value_string parts = mk_val<value_string>();
        size_t total_bytes = 0;
        gather_string_parts_recursive(val, parts, total_bytes, max_bytes, 0);
        // join consecutive parts with the same type
        auto & p = parts->val_str.parts;
        if (p.empty()) {
            return parts;
        }
        size_t w = 0;
        for (size_t r = 1; r < p.size(); r++) {
            if (p[w].is_input == p[r].is_input) {
                p[w].val += p[r].val;
            } else {
                w++;
                if (w != r) {
                    // the guard is needed, self-move leaves the string in an unspecified state
                    p[w] = std::move(p[r]);
                }
            }
        }
        p.resize(w + 1);
        return parts;
    }

    static std::string debug_dump_program(const program & prog, const std::string & src);
};

} // namespace jinja
