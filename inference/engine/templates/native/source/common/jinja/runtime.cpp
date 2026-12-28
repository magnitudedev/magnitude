#include "lexer.h"
#include "runtime.h"
#include "value.h"
#include "utils.h"

#include <string>
#include <vector>
#include <memory>
#include <cmath>
#include <limits>

#define FILENAME "jinja-runtime"

bool g_jinja_debug = false;

namespace jinja {

void enable_debug(bool enable) {
    g_jinja_debug = enable;
}

static value_string exec_statements(const statements & stmts, context & ctx) {
    value_string str = mk_val<value_string>();
    size_t total_bytes = 0;
    const size_t max_bytes = ctx.state->max_output_bytes;
    for (const auto & stmt : stmts) {
        JJ_DEBUG("Executing statement of type %s", stmt->type().c_str());
        gather_string_parts_recursive(stmt->execute(ctx), str, total_bytes, max_bytes, 0);
    }
    return str;
}

static std::string get_line_col(const std::string & source, size_t pos) {
    size_t line = 1;
    size_t col = 1;
    for (size_t i = 0; i < pos && i < source.size(); i++) {
        if (source[i] == '\n') {
            line++;
            col = 1;
        } else {
            col++;
        }
    }
    return "line " + std::to_string(line) + ", column " + std::to_string(col);
}

static void ensure_key_type_allowed(const value & val) {
    if (!val->is_hashable()) {
        throw std::runtime_error("Type: " + val->type() + " is not allowed as object key");
    }
}

// execute with error handling
value statement::execute(context & ctx) {
    struct exec_depth_guard {
        exec_state * state;
        explicit exec_depth_guard(exec_state * s) : state(s) {
            if (state->depth >= state->max_depth) {
                throw std::runtime_error("maximum recursion depth exceeded (" + std::to_string(state->max_depth) + ")");
            }
            ++state->depth;
        }
        ~exec_depth_guard() { --state->depth; }
    };
    try {
        exec_depth_guard dg(ctx.state.get());
        ctx.state->check_step();
        return execute_impl(ctx);
    } catch (const continue_statement::signal & /* ex */) {
        throw;
    } catch (const break_statement::signal & /* ex */) {
        throw;
    } catch (const rethrown_exception & /* ex */) {
        throw;
    } catch (const not_implemented_exception & /* ex */) {
        throw;
    } catch (const std::exception & e) {
        const std::string & source = *ctx.src;
        if (source.empty()) {
            std::ostringstream oss;
            oss << "\nError executing " << type() << " at position " << pos << ": " << e.what();
            throw rethrown_exception(oss.str());
        } else {
            std::ostringstream oss;
            oss << "\n------------\n";
            oss << "While executing " << type() << " at " << get_line_col(source, pos) << " in source:\n";
            oss << peak_source(source, pos) << "\n";
            oss << "Error: " << e.what();
            // throw as another exception to avoid repeated formatting
            throw rethrown_exception(oss.str());
        }
    }
}

value identifier::execute_impl(context & ctx) {
    if (value * found = ctx.find_val(val)) {
        if (ctx.is_get_stats) {
            value_t::stats_t::mark_used(*found);
        }
        JJ_DEBUG("Identifier '%s' found, type = %s", val.c_str(), (*found)->type().c_str());
        return *found;
    }
    const auto & builtins = global_builtins();
    auto bit = builtins.find(val);
    if (bit != builtins.end()) {
        JJ_DEBUG("Identifier '%s' found in builtins", val.c_str());
        return mk_val<value_func>(val, bit->second);
    } else {
        JJ_DEBUG("Identifier '%s' not found, returning undefined", val.c_str());
        return mk_val<value_undefined>(val);
    }
}

value object_literal::execute_impl(context & ctx) {
    auto obj = mk_val<value_object>();
    for (const auto & pair : val) {
        value key = pair.first->execute(ctx);
        value val = pair.second->execute(ctx);
        JJ_DEBUG("Object literal: setting key '%s' with value type %s", key->as_string().str().c_str(), val->type().c_str());
        obj->insert(key, val);
    }
    return obj;
}

value binary_expression::execute_impl(context & ctx) {
    value left_val = left->execute(ctx);

    // Logical operators
    if (op.value == "and") {
        JJ_DEBUG("Executing logical test: %s AND %s", left->type().c_str(), right->type().c_str());
        return left_val->as_bool() ? right->execute(ctx) : std::move(left_val);
    } else if (op.value == "or") {
        JJ_DEBUG("Executing logical test: %s OR %s", left->type().c_str(), right->type().c_str());
        return left_val->as_bool() ? std::move(left_val) : right->execute(ctx);
    }

    // Equality operators
    value right_val = right->execute(ctx);
    JJ_DEBUG("Executing binary expression %s '%s' %s", left_val->type().c_str(), op.value.c_str(), right_val->type().c_str());
    if (op.value == "==") {
        return mk_val<value_bool>(*left_val == *right_val);
    } else if (op.value == "!=") {
        return mk_val<value_bool>(!(*left_val == *right_val));
    }

    auto workaround_concat_null_with_str = [&](value & res) -> bool {
        bool is_left_null  = left_val->is_none()  || left_val->is_undefined();
        bool is_right_null = right_val->is_none() || right_val->is_undefined();
        bool is_left_str   = is_val<value_string>(left_val);
        bool is_right_str  = is_val<value_string>(right_val);
        if ((is_left_null && is_right_str) || (is_right_null && is_left_str)) {
            JJ_DEBUG("%s", "Workaround: treating null/undefined as empty string for string concatenation");
            string left_str  = is_left_null  ? string() : left_val->as_string();
            string right_str = is_right_null ? string() : right_val->as_string();
            auto output = left_str.append(right_str);
            res = mk_val<value_string>(std::move(output));
            return true;
        }
        return false;
    };

    auto test_is_in = [&]() -> bool {
        func_args args(ctx);
        args.push_back(left_val);
        args.push_back(right_val);
        return global_builtins().at("test_is_in")(args)->as_bool();
    };

    // Handle undefined and null values
    if (is_val<value_undefined>(left_val) || is_val<value_undefined>(right_val)) {
        if (is_val<value_undefined>(right_val) && (op.value == "in" || op.value == "not in")) {
            // Special case: `anything in undefined` is `false` and `anything not in undefined` is `true`
            return mk_val<value_bool>(op.value == "not in");
        }
        if (op.value == "+" || op.value == "~") {
            value res = mk_val<value_undefined>();
            if (workaround_concat_null_with_str(res)) {
                return res;
            }
        }
        throw std::runtime_error("Cannot perform operation " + op.value + " on undefined values");
    } else if (is_val<value_none>(left_val) || is_val<value_none>(right_val)) {
        if (!is_val<value_none>(right_val) && (op.value == "in" || op.value == "not in")) {
            // case: none in {'low': 1}
            // A null left operand is looked up like any other value.
            bool member = test_is_in();
            return mk_val<value_bool>(op.value == "in" ? member : !member);
        }
        if (op.value == "+" || op.value == "~") {
            value res = mk_val<value_undefined>();
            if (workaround_concat_null_with_str(res)) {
                return res;
            }
        }
        throw std::runtime_error("Cannot perform operation on null values");
    }

    // Float operations
    if ((is_val<value_int>(left_val) || is_val<value_float>(left_val)) &&
        (is_val<value_int>(right_val) || is_val<value_float>(right_val))) {
        double a = left_val->as_float();
        double b = right_val->as_float();
        if (op.value == "+" || op.value == "-" || op.value == "*") {
            double res = (op.value == "+") ? a + b : (op.value == "-") ? a - b : a * b;
            JJ_DEBUG("Arithmetic operation: %f %s %f = %f", a, op.value.c_str(), b, res);
            bool is_float = is_val<value_float>(left_val) || is_val<value_float>(right_val);
            if (is_float) {
                return mk_val<value_float>(res);
            } else {
                if (!std::isfinite(res) || res < -9223372036854775808.0 || res >= 9223372036854775808.0) {
                    throw std::overflow_error("integer overflow");
                }
                return mk_val<value_int>(static_cast<int64_t>(res));
            }
        } else if (op.value == "/") {
            JJ_DEBUG("Division operation: %f / %f", a, b);
            if (b == 0.0) {
                throw std::runtime_error("division by zero");
            }
            return mk_val<value_float>(a / b);
        } else if (op.value == "%") {
            if (b == 0.0) {
                throw std::runtime_error("modulo by zero");
            }
            double rem = std::fmod(a, b);
            JJ_DEBUG("Modulo operation: %f %% %f = %f", a, b, rem);
            bool is_float = is_val<value_float>(left_val) || is_val<value_float>(right_val);
            if (is_float) {
                return mk_val<value_float>(rem);
            } else {
                if (!std::isfinite(rem) || rem < -9223372036854775808.0 || rem >= 9223372036854775808.0) {
                    throw std::overflow_error("integer overflow");
                }
                return mk_val<value_int>(static_cast<int64_t>(rem));
            }
        } else if (op.value == "<") {
            JJ_DEBUG("Comparison operation: %f < %f is %d", a, b, a < b);
            return mk_val<value_bool>(a < b);
        } else if (op.value == ">") {
            JJ_DEBUG("Comparison operation: %f > %f is %d", a, b, a > b);
            return mk_val<value_bool>(a > b);
        } else if (op.value == ">=") {
            JJ_DEBUG("Comparison operation: %f >= %f is %d", a, b, a >= b);
            return mk_val<value_bool>(a >= b);
        } else if (op.value == "<=") {
            JJ_DEBUG("Comparison operation: %f <= %f is %d", a, b, a <= b);
            return mk_val<value_bool>(a <= b);
        }
    }

    // Array operations
    if (is_val<value_array>(left_val) && is_val<value_array>(right_val)) {
        if (op.value == "+") {
            auto & left_arr = left_val->as_array();
            auto & right_arr = right_val->as_array();
            const size_t max_coll = ctx.state->max_collection_size;
            if (left_arr.size() > max_coll || right_arr.size() > max_coll - left_arr.size()) {
                ctx.state->check_collection_size(max_coll + 1);
            }
            auto result = mk_val<value_array>();
            for (const auto & item : left_arr) {
                result->push_back(item);
            }
            for (const auto & item : right_arr) {
                result->push_back(item);
            }
            return result;
        }
    } else if (is_val<value_array>(right_val)) {
        // case: 1 in [0, 1, 2]
        bool member = test_is_in();
        if (op.value == "in") {
            return mk_val<value_bool>(member);
        } else if (op.value == "not in") {
            return mk_val<value_bool>(!member);
        }
    }

    // String concatenation with ~ and +
    if ((is_val<value_string>(left_val) || is_val<value_string>(right_val)) &&
            (op.value == "~" || op.value == "+")) {
        JJ_DEBUG("String concatenation with %s operator", op.value.c_str());
        const size_t max_bytes = ctx.state->max_output_bytes;
        string left_str = left_val->as_string_depth(0, max_bytes);
        string right_str = right_val->as_string_depth(0, max_bytes);
        const size_t left_len = left_str.length();
        const size_t right_len = right_str.length();
        if (left_len > max_bytes || right_len > max_bytes - left_len) {
            ctx.state->check_output_bytes(max_bytes + 1);
        }
        auto output = left_str.append(right_str);
        auto res = mk_val<value_string>();
        res->val_str = std::move(output);
        return res;
    }

    // Python-style string repetition
    // TODO: support array/tuple repetition (e.g., [1, 2] * 3 → [1, 2, 1, 2, 1, 2])
    if (op.value == "*" &&
            ((is_val<value_string>(left_val) && is_val<value_int>(right_val)) ||
             (is_val<value_int>(left_val) && is_val<value_string>(right_val)))) {
        const auto & str = is_val<value_string>(left_val) ? left_val->as_string() : right_val->as_string();
        const int64_t repeat = is_val<value_int>(right_val) ? right_val->as_int() : left_val->as_int();
        auto res = mk_val<value_string>();
        const size_t str_len = str.length();
        if (repeat <= 0 || str_len == 0) {
            return res;
        }
        const size_t max_bytes = ctx.state->max_output_bytes;
        if (static_cast<size_t>(repeat) > max_bytes / str_len) {
            ctx.state->check_output_bytes(max_bytes + 1);
        }
        for (int64_t i = 0; i < repeat; ++i) {
            res->val_str.append(str);
        }
        return res;
    }

    // String membership
    if (is_val<value_string>(left_val) && is_val<value_string>(right_val)) {
        // case: "a" in "abc"
        bool member = test_is_in();
        if (op.value == "in") {
            return mk_val<value_bool>(member);
        } else if (op.value == "not in") {
            return mk_val<value_bool>(!member);
        }
    }

    // Value key in object
    if (is_val<value_object>(right_val)) {
        // case: key in {key: value}
        bool member = test_is_in();
        if (op.value == "in") {
            return mk_val<value_bool>(member);
        } else if (op.value == "not in") {
            return mk_val<value_bool>(!member);
        }
    }

    throw std::runtime_error("Unknown operator \"" + op.value + "\" between " + left_val->type() + " and " + right_val->type());
}

static value try_builtin_func_opt(context & ctx, const std::string & name, value & input) {
    JJ_DEBUG("Trying built-in function '%s' for type %s", name.c_str(), input->type().c_str());
    if (ctx.is_get_stats) {
        value_t::stats_t::mark_used(input);
        input->stats.record_op(name);
    }
    if (auto * obj = cast_val<value_object>(input); obj && !obj->has_builtins) {
        return nullptr;
    }
    const auto & builtins = input->get_builtins();
    auto it = builtins.find(name);
    if (it != builtins.end()) {
        JJ_DEBUG("Binding built-in '%s'", name.c_str());
        return mk_val<value_func>(name, it->second, input);
    }
    return nullptr;
}

static value try_builtin_func(context & ctx, const std::string & name, value & input, bool undef_on_missing = false) {
    if (value found = try_builtin_func_opt(ctx, name, input)) {
        return found;
    }
    if (undef_on_missing) {
        return mk_val<value_undefined>(name);
    }
    throw std::runtime_error("Unknown (built-in) filter '" + name + "' for type " + input->type());
}

static value try_filter_func(context & ctx, const std::string & name, value & input) {
    JJ_DEBUG("Trying built-in filter '%s' for type %s", name.c_str(), input->type().c_str());
    if (ctx.is_get_stats) {
        value_t::stats_t::mark_used(input);
        input->stats.record_op(name);
    }
    const auto & filters = input->get_filters();
    auto it = filters.find(name);
    if (it != filters.end()) {
        JJ_DEBUG("Binding built-in filter '%s'", name.c_str());
        return mk_val<value_func>(name, it->second, input);
    }
    throw std::runtime_error("Unknown (built-in) filter '" + name + "' for type " + input->type());
}

static value apply_filter_node(context & ctx, value input, const statement_ptr & filter) {
    JJ_DEBUG("Applying filter to %s", input->type().c_str());

    std::string filter_id;
    func_args args(ctx);
    if (is_stmt<identifier>(filter)) {
        filter_id = cast_stmt<identifier>(filter)->val;
    } else if (is_stmt<call_expression>(filter)) {
        auto call = cast_stmt<call_expression>(filter);
        if (!is_stmt<identifier>(call->callee)) {
            throw std::runtime_error("Filter callee must be an identifier");
        }
        filter_id = cast_stmt<identifier>(call->callee)->val;
        for (const auto & arg_expr : call->args) {
            args.push_back(arg_expr->execute(ctx));
        }
    } else {
        throw std::runtime_error("Invalid filter expression");
    }

    return apply_filter_by_name(ctx, std::move(filter_id), std::move(input), args);
}

value apply_filter_by_name(context & ctx, std::string filter_id, value input, const func_args & args) {
    if (filter_id == "count") {
        filter_id = "length";
    } else if (filter_id == "d") {
        filter_id = "default";
    } else if (filter_id == "e") {
        filter_id = "escape";
    } else if (filter_id == "trim") {
        filter_id = "strip";
    }

    JJ_DEBUG("Applying filter '%s' to %s", filter_id.c_str(), input->type().c_str());
    if (!input->is_undefined() && !is_val<value_string>(input) && (
        filter_id == "capitalize" ||
        filter_id == "lower" ||
        filter_id == "replace" ||
        filter_id == "strip" ||
        filter_id == "title" ||
        filter_id == "upper" ||
        filter_id == "wordcount"
    )) {
        JJ_DEBUG("Coercing %s to String for '%s' filter", input->type().c_str(), filter_id.c_str());
        input = mk_val<value_string>(input->as_string());
    }
    return try_filter_func(ctx, filter_id, input)->invoke(args);
}

value filter_expression::execute_impl(context & ctx) {
    value input = operand ? operand->execute(ctx) : val;
    return apply_filter_node(ctx, std::move(input), filter);
}

value filter_statement::execute_impl(context & ctx) {
    // eval body as string, then apply filter without mutating the shared AST
    auto body_val = exec_statements(body, ctx);
    value_string parts = mk_val<value_string>();
    size_t total_bytes = 0;
    gather_string_parts_recursive(body_val, parts, total_bytes, ctx.state->max_output_bytes, 0);

    JJ_DEBUG("FilterStatement: applying filter to body string of length %zu", parts->val_str.length());
    return apply_filter_node(ctx, std::move(parts), filter);
}

value test_expression::execute_impl(context & ctx) {
    // NOTE: "value is something" translates to function call "test_is_something(value)"
    const auto & builtins = global_builtins();

    std::string test_id;
    value input = operand->execute(ctx);

    func_args args(ctx);
    args.push_back(input);

    if (is_stmt<identifier>(test)) {
        test_id = cast_stmt<identifier>(test)->val;
    } else if (is_stmt<call_expression>(test)) {
        auto call = cast_stmt<call_expression>(test);
        if (!is_stmt<identifier>(call->callee)) {
            throw std::runtime_error("Test callee must be an identifier");
        }
        test_id = cast_stmt<identifier>(call->callee)->val;

        JJ_DEBUG("Applying test '%s' with arguments to %s", test_id.c_str(), input->type().c_str());
        for (const auto & arg_expr : call->args) {
            args.push_back(arg_expr->execute(ctx));
        }

    } else {
        throw std::runtime_error("Invalid test expression");
    }

    const std::string test_name = "test_is_" + test_id;
    auto it = builtins.find(test_name);
    JJ_DEBUG("Test expression %s '%s' %s (using function '%s')", operand->type().c_str(), test_id.c_str(), negate ? "(negate)" : "", test_name.c_str());
    if (it == builtins.end()) {
        throw std::runtime_error("Unknown test '" + test_id + "'");
    }

    if (ctx.is_get_stats) {
        value_t::stats_t::mark_used(input);
        input->stats.record_op(test_name);
    }

    auto res = it->second(args);

    if (negate) {
        return mk_val<value_bool>(!res->as_bool());
    } else {
        return res;
    }
}

value unary_expression::execute_impl(context & ctx) {
    value operand_val = argument->execute(ctx);
    JJ_DEBUG("Executing unary expression with operator '%s'", op.value.c_str());

    if (op.value == "not") {
        return mk_val<value_bool>(!operand_val->as_bool());
    } else if (op.value == "-") {
        if (is_val<value_int>(operand_val)) {
            int64_t v = operand_val->as_int();
            if (v == std::numeric_limits<int64_t>::min()) {
                throw std::overflow_error("integer overflow");
            }
            return mk_val<value_int>(-v);
        } else if (is_val<value_float>(operand_val)) {
            return mk_val<value_float>(-operand_val->as_float());
        } else {
            throw std::runtime_error("Unary - operator requires numeric operand");
        }
    }

    throw std::runtime_error("Unknown unary operator '" + op.value + "'");
}

value if_statement::execute_impl(context & ctx) {
    value test_val = test->execute(ctx);

    value_string str = mk_val<value_string>();
    size_t total_bytes = 0;
    const size_t max_bytes = ctx.state->max_output_bytes;
    if (test_val->as_bool()) {
        for (auto & stmt : body) {
            JJ_DEBUG("IF --> Executing THEN body, current block: %s", stmt->type().c_str());
            gather_string_parts_recursive(stmt->execute(ctx), str, total_bytes, max_bytes, 0);
        }
    } else {
        for (auto & stmt : alternate) {
            JJ_DEBUG("IF --> Executing ELSE body, current block: %s", stmt->type().c_str());
            gather_string_parts_recursive(stmt->execute(ctx), str, total_bytes, max_bytes, 0);
        }
    }
    return str;
}

value for_statement::execute_impl(context & ctx) {
    jinja::select_expression * select_expr = cast_stmt<select_expression>(iterable);
    statement_ptr test_expr_nullptr;

    statement_ptr & iter_expr = [&]() -> statement_ptr & {
        auto tmp = cast_stmt<select_expression>(iterable);
        return tmp ? tmp->lhs : iterable;
    }();
    statement_ptr & test_expr = [&]() -> statement_ptr & {
        auto tmp = cast_stmt<select_expression>(iterable);
        return tmp ? tmp->test : test_expr_nullptr;
    }();

    JJ_DEBUG("Executing for statement, iterable type: %s", iter_expr->type().c_str());

    value iterable_val = iter_expr->execute(ctx);

    // mark the variable being iterated as used for stats
    if (ctx.is_get_stats) {
        value_t::stats_t::mark_used(iterable_val);
        iterable_val->stats.op_flags |= value_t::stats_t::OP_ARRAY_ACCESS;
    }

    if (iterable_val->is_undefined()) {
        JJ_DEBUG("%s", "For loop iterable is undefined, skipping loop");
        iterable_val = mk_val<value_array>();
    }

    if (!is_val<value_array>(iterable_val) && !is_val<value_object>(iterable_val) && !is_val<value_string>(iterable_val)) {
        throw std::runtime_error("Expected iterable or object type in for loop: got " + iterable_val->type());
    }

    std::vector<value> items;
    if (is_val<value_object>(iterable_val)) {
        JJ_DEBUG("%s", "For loop over object keys");
        auto & obj = iterable_val->as_ordered_object();
        ctx.state->check_collection_size(obj.size());
        items.reserve(obj.size());
        for (auto & p : obj) {
            auto tuple = mk_val<value_tuple>(p);
            items.push_back(std::move(tuple));
        }
        if (ctx.is_get_stats) {
            value_t::stats_t::mark_used(iterable_val);
        }
    } else if (is_val<value_string>(iterable_val)) {
        JJ_DEBUG("%s", "For loop over string characters");
        const auto & jstr = iterable_val->as_string();
        const std::string s = jstr.str();
        ctx.state->check_collection_size(s.size());
        items.reserve(s.size());
        for (char ch : s) {
            auto c = mk_val<value_string>(std::string(1, ch));
            c->val_str.mark_input_based_on(jstr);
            items.push_back(std::move(c));
        }
        if (ctx.is_get_stats) {
            value_t::stats_t::mark_used(iterable_val);
        }
    } else {
        JJ_DEBUG("%s", "For loop over array items");
        auto & arr = iterable_val->as_array();
        ctx.state->check_collection_size(arr.size());
        items.reserve(arr.size());
        for (const auto & item : arr) {
            items.push_back(item);
        }
        if (ctx.is_get_stats) {
            value_t::stats_t::mark_used(iterable_val);
            iterable_val->stats.op_flags |= value_t::stats_t::OP_ARRAY_ACCESS;
        }
    }

    const identifier * single_var = cast_stmt<identifier>(loopvar);
    const tuple_literal * tuple_var = cast_stmt<tuple_literal>(loopvar);
    const bool is_object_iter = is_val<value_object>(iterable_val);

    std::vector<const std::string *> tuple_names;
    if (tuple_var && !items.empty()) {
        tuple_names.reserve(tuple_var->val.size());
    }

    auto bind_loopvar = [&](context & target, const value & item) {
        if (single_var) {
            target.set_val(single_var->val, item);
        } else {
            auto & c_arr = item->as_array();
            for (size_t j = 0; j < tuple_var->val.size(); ++j) {
                if (!is_stmt<identifier>(tuple_var->val[j])) {
                    throw std::runtime_error("Cannot unpack non-identifier type: " + tuple_var->val[j]->type());
                }
                target.set_val(cast_stmt<identifier>(tuple_var->val[j])->val, c_arr[j]);
            }
        }
    };

    std::vector<value> filtered_items;
    filtered_items.reserve(items.size());
    for (size_t i = 0; i < items.size(); ++i) {
        value current = items[i];

        if (single_var) {
            if (is_object_iter) {
                // case example: {% for key in dict %}
                current = items[i]->as_array()[0];
            }
        } else if (tuple_var) {
            // case example: {% for key, value in dict %}
            if (!is_val<value_array>(current)) {
                throw std::runtime_error("Cannot unpack non-iterable type: " + current->type());
            }
            auto & c_arr = current->as_array();
            if (tuple_var->val.size() != c_arr.size()) {
                throw std::runtime_error(std::string("Too ") + (tuple_var->val.size() > c_arr.size() ? "few" : "many") + " items to unpack");
            }
        } else {
            throw std::runtime_error("Invalid loop variable(s): " + loopvar->type());
        }

        if (select_expr && test_expr) {
            context loop_scope(ctx);
            bind_loopvar(loop_scope, current);
            value test_val = test_expr->execute(loop_scope);
            if (!test_val->as_bool()) {
                continue;
            }
        }
        JJ_DEBUG("For loop: adding item type %s at index %zu", current->type().c_str(), i);
        filtered_items.push_back(std::move(current));
    }
    JJ_DEBUG("For loop: %zu items after filtering", filtered_items.size());

    value_string str = mk_val<value_string>();
    size_t total_bytes = 0;
    const size_t max_bytes = ctx.state->max_output_bytes;

    if (filtered_items.empty()) {
        JJ_DEBUG("%s", "For loop complete, total iterations: 0");
        for (auto & stmt : default_block) {
            gather_string_parts_recursive(stmt->execute(ctx), str, total_bytes, max_bytes, 0);
        }
        return str;
    }

    if (tuple_var) {
        for (size_t j = 0; j < tuple_var->val.size(); ++j) {
            if (!is_stmt<identifier>(tuple_var->val[j])) {
                throw std::runtime_error("Cannot unpack non-identifier type: " + tuple_var->val[j]->type());
            }
            tuple_names.push_back(&cast_stmt<identifier>(tuple_var->val[j])->val);
        }
    }

    active_loop_state loop_state;
    loop_state.items = &filtered_items;
    std::vector<std::pair<std::string, value>> iteration_assignments;

    // Save pre-loop bindings for loop variables and active loop/iteration state without
    // copying the entire enclosing environment map, restoring everything on exit or throw.
    // Declared after `loop_state` and `iteration_assignments` so its destructor runs first.
    struct loop_scope_guard {
        context & ctx;
        std::vector<std::pair<std::string, value>> * prev_iter_assignments;
        active_loop_state * prev_active_loop;
        bool prev_active_loop_shadowed;
        std::vector<std::pair<const std::string *, value>> saved_vars;

        loop_scope_guard(context & c, const identifier * single, const std::vector<const std::string *> & tuple)
            : ctx(c),
              prev_iter_assignments(c.iteration_assignments),
              prev_active_loop(c.active_loop),
              prev_active_loop_shadowed(c.active_loop_shadowed) {
            if (single) {
                saved_vars.emplace_back(&single->val, c.save_env_binding(single->val));
            } else {
                saved_vars.reserve(tuple.size());
                for (const std::string * name : tuple) {
                    saved_vars.emplace_back(name, c.save_env_binding(*name));
                }
            }
        }
        ~loop_scope_guard() {
            if (ctx.iteration_assignments && !ctx.iteration_assignments->empty()) {
                ctx.end_iteration();
            }
            for (auto it = saved_vars.rbegin(); it != saved_vars.rend(); ++it) {
                ctx.restore_env_binding(*it->first, std::move(it->second));
            }
            ctx.iteration_assignments = prev_iter_assignments;
            ctx.active_loop = prev_active_loop;
            ctx.active_loop_shadowed = prev_active_loop_shadowed;
        }
    } scope_guard(ctx, single_var, tuple_names);

    for (size_t i = 0; i < filtered_items.size(); i++) {
        ctx.state->check_step(8);
        JJ_DEBUG("For loop iteration %zu/%zu", i + 1, filtered_items.size());
        ctx.iteration_assignments = nullptr;
        loop_state.index = i;
        loop_state.materialized.reset();
        ctx.active_loop = &loop_state;
        ctx.active_loop_shadowed = false;
        if (single_var) {
            ctx.set_val(single_var->val, filtered_items[i]);
        } else {
            auto & c_arr = filtered_items[i]->as_array();
            for (size_t j = 0; j < tuple_names.size(); ++j) {
                ctx.set_val(*tuple_names[j], c_arr[j]);
            }
        }
        ctx.iteration_assignments = &iteration_assignments;
        bool broken = false;
        try {
            for (auto & stmt : body) {
                gather_string_parts_recursive(stmt->execute(ctx), str, total_bytes, max_bytes, 0);
            }
        } catch (const continue_statement::signal &) {
        } catch (const break_statement::signal &) {
            broken = true;
        }
        ctx.end_iteration();
        ctx.iteration_assignments = nullptr;
        if (broken) {
            break;
        }
    }

    JJ_DEBUG("For loop complete, total iterations: %zu", filtered_items.size());
    return str;
}

value set_statement::execute_impl(context & ctx) {
    auto rhs = val ? val->execute(ctx) : exec_statements(body, ctx);

    if (is_stmt<identifier>(assignee)) {
        // case: {% set my_var = value %}
        auto var_name = cast_stmt<identifier>(assignee)->val;
        JJ_DEBUG("Setting global variable '%s' with value type %s", var_name.c_str(), rhs->type().c_str());
        ctx.set_val(var_name, rhs);

    } else if (is_stmt<tuple_literal>(assignee)) {
        // case: {% set a, b = value %}
        auto tuple = cast_stmt<tuple_literal>(assignee);
        if (!is_val<value_array>(rhs)) {
            throw std::runtime_error("Cannot unpack non-iterable type in set: " + rhs->type());
        }
        auto & arr = rhs->as_array();
        if (arr.size() != tuple->val.size()) {
            throw std::runtime_error(std::string("Too ") + (tuple->val.size() > arr.size() ? "few" : "many") + " items to unpack in set");
        }
        for (size_t i = 0; i < tuple->val.size(); ++i) {
            auto & elem = tuple->val[i];
            if (!is_stmt<identifier>(elem)) {
                throw std::runtime_error("Cannot unpack to non-identifier in set: " + elem->type());
            }
            auto var_name = cast_stmt<identifier>(elem)->val;
            ctx.set_val(var_name, arr[i]);
        }

    } else if (is_stmt<member_expression>(assignee)) {
        // case: {% set ns.my_var = value %}
        auto member = cast_stmt<member_expression>(assignee);
        if (member->computed) {
            throw std::runtime_error("Cannot assign to computed member");
        }
        if (!is_stmt<identifier>(member->property)) {
            throw std::runtime_error("Cannot assign to member with non-identifier property");
        }
        auto prop_name = cast_stmt<identifier>(member->property)->val;

        value object = member->object->execute(ctx);
        if (!is_val<value_object>(object)) {
            throw std::runtime_error("Cannot assign to member of non-object");
        }
        auto obj_ptr = cast_val<value_object>(object);
        JJ_DEBUG("Setting object property '%s' with value type %s", prop_name.c_str(), rhs->type().c_str());
        obj_ptr->insert(prop_name, rhs);

    } else {
        throw std::runtime_error("Invalid LHS inside assignment expression: " + assignee->type());
    }
    return mk_val<value_undefined>();
}

static inline void bind_parameters(const std::string & name, const statements & this_args, const func_args & args, context & ctx) {
    const size_t expected_count = this_args.size();
    const size_t input_count = args.count();

    JJ_DEBUG("Invoking '%s' with %zu input arguments (expected %zu)", name.c_str(), input_count, expected_count);
    for (size_t i = 0; i < expected_count; ++i) {
        if (i < input_count) {
            if (is_stmt<identifier>(this_args[i])) {
                // normal parameter
                std::string param_name = cast_stmt<identifier>(this_args[i])->val;
                value param_value = args.get_kwarg_or_pos(param_name, i);
                JJ_DEBUG("  Binding parameter '%s' to argument of type %s", param_name.c_str(), param_value->type().c_str());
                ctx.set_val(param_name, param_value);
            } else if (is_stmt<keyword_argument_expression>(this_args[i])) {
                // default argument used as normal parameter
                auto kwarg = cast_stmt<keyword_argument_expression>(this_args[i]);
                if (!is_stmt<identifier>(kwarg->key)) {
                    throw std::runtime_error("Keyword argument key must be an identifier in '" + name + "'");
                }
                std::string param_name = cast_stmt<identifier>(kwarg->key)->val;
                value param_value = args.get_kwarg_or_pos(param_name, i);
                JJ_DEBUG("  Binding parameter '%s' to argument of type %s", param_name.c_str(), param_value->type().c_str());
                ctx.set_val(param_name, param_value);
            } else {
                throw std::runtime_error("Invalid parameter type in '" + name + "'");
            }
        } else {
            auto & default_arg = this_args[i];
            if (is_stmt<keyword_argument_expression>(default_arg)) {
                auto kwarg = cast_stmt<keyword_argument_expression>(default_arg);
                if (!is_stmt<identifier>(kwarg->key)) {
                    throw std::runtime_error("Keyword argument key must be an identifier in '" + name + "'");
                }
                std::string param_name = cast_stmt<identifier>(kwarg->key)->val;
                JJ_DEBUG("  Binding parameter '%s' to default argument of type %s", param_name.c_str(), kwarg->val->type().c_str());
                ctx.set_val(param_name, kwarg->val->execute(args.ctx));
            } else {
                throw std::runtime_error("Not enough arguments provided to '" + name + "'");
            }
            //std::string param_name = cast_stmt<identifier>(default_args[i])->val;
            //JJ_DEBUG("  Binding parameter '%s' to default", param_name.c_str());
            //ctx.var[param_name] = default_args[i]->execute(ctx);
        }
    }
}

value macro_statement::execute_impl(context & ctx) {
    if (!is_stmt<identifier>(this->name)) {
        throw std::runtime_error("Macro name must be an identifier");
    }
    std::string name = cast_stmt<identifier>(this->name)->val;

    const func_handler func = [this, name](const func_args & args) -> value {
        context macro_ctx(args.ctx); // new scope for macro execution

        bind_parameters(name, this->args, args, macro_ctx);

        // execute macro body
        JJ_DEBUG("Executing macro '%s' body with %zu statements", name.c_str(), this->body.size());
        auto res = exec_statements(this->body, macro_ctx);
        JJ_DEBUG("Macro '%s' execution complete, result: %s", name.c_str(), res->val_str.str().c_str());
        return res;
    };

    JJ_DEBUG("Defining macro '%s' with %zu parameters", name.c_str(), args.size());
    ctx.set_val(name, mk_val<value_func>(name, func));
    return mk_val<value_undefined>();
}

value call_statement::execute_impl(context & ctx) {
    auto call_expr = cast_stmt<call_expression>(this->call);
    if (!call_expr) {
        throw std::runtime_error("Call statement requires a valid call expression");
    }

    value callee_val = call_expr->callee->execute(ctx);
    if (!is_val<value_func>(callee_val)) {
        throw std::runtime_error("Callee is not a function: got " + callee_val->type());
    }
    auto * callee_func = cast_val<value_func>(callee_val);

    context caller_ctx(ctx); // new scope for caller execution

    const func_handler func = [this, caller_ctx = std::move(caller_ctx)](const func_args & args) -> value {
        context block_ctx(caller_ctx); // new scope for block execution

        bind_parameters("caller", this->caller_args, args, block_ctx);

        JJ_DEBUG("Executing call body with %zu statements", this->body.size());
        auto res = exec_statements(this->body, block_ctx);
        JJ_DEBUG("Call body execution complete, result: %s", res->val_str.str().c_str());
        return res;
    };

    context call_ctx(ctx);
    call_ctx.set_val("caller", mk_val<value_func>("caller", func));

    func_args args(call_ctx);

    for (const auto & arg_expr : call_expr->args) {
        auto arg_val = arg_expr->execute(ctx);
        JJ_DEBUG("  Argument type: %s", arg_val->type().c_str());
        args.push_back(arg_val);
    }

    JJ_DEBUG("Calling macro '%s' with %zu arguments", callee_func->name.c_str(), args.count());
    return callee_func->invoke(args);
}

value member_expression::execute_impl(context & ctx) {
    value object = this->object->execute(ctx);

    value property;
    if (this->computed) {
        // syntax: obj[expr]
        JJ_DEBUG("Member expression, computing property type %s", this->property->type().c_str());

        int64_t arr_size = 0;
        if (is_val<value_array>(object)) {
            arr_size = object->as_array().size();
        } else if (is_val<value_string>(object)) {
            arr_size = object->as_string().length();
        }

        if (is_stmt<slice_expression>(this->property)) {
            auto s = cast_stmt<slice_expression>(this->property);
            value step_val  = s->step_expr  ? s->step_expr->execute(ctx)  : mk_val<value_int>(1);
            value start_val = s->start_expr ? s->start_expr->execute(ctx) : (step_val->as_int() < 0 ? mk_val<value_int>(arr_size - 1) : mk_val<value_int>(0));
            value stop_val  = s->stop_expr  ? s->stop_expr->execute(ctx)  : (step_val->as_int() < 0 ? mk_val<value_int>(-1) : mk_val<value_int>(arr_size));

            // translate to function call: obj.slice(start, stop, step)
            JJ_DEBUG("Member expression is a slice: start %s, stop %s, step %s",
                     start_val->as_repr().c_str(),
                     stop_val->as_repr().c_str(),
                     step_val->as_repr().c_str());
            auto slice_func = try_builtin_func(ctx, "slice", object);
            func_args args(ctx);
            args.push_back(start_val);
            args.push_back(stop_val);
            args.push_back(step_val);
            return slice_func->invoke(args);
        } else {
            property = this->property->execute(ctx);
        }
    } else if (is_stmt<integer_literal>(this->property)) {
        // syntax: obj.index
        property = mk_val<value_int>(cast_stmt<integer_literal>(this->property)->val);
        if (property->as_int() < 0) {
            throw std::runtime_error("Static member property cannot be negative");
        }
    } else {
        // syntax: obj.prop
        if (!is_stmt<identifier>(this->property)) {
            throw std::runtime_error("Static member property must be an identifier");
        }
        const std::string & prop = cast_stmt<identifier>(this->property)->val;
        JJ_DEBUG("Member expression, object type %s, static property '%s'", object->type().c_str(), prop.c_str());

        // behavior of jinja2: obj having prop as a built-in function AND 'prop', as an object key,
        // then obj.prop returns the built-in function, not the property value.
        // while obj['prop'] returns the property value.
        // example: {"obj": {"items": 123}} -> obj.items is the built-in function, obj['items'] is 123

        if (value builtin = try_builtin_func_opt(ctx, prop, object)) {
            return builtin;
        }
        if (auto * obj = cast_val<value_object>(object)) {
            if (value * found = obj->find_key(prop)) {
                if (ctx.is_get_stats) {
                    value_t::stats_t::mark_used(*found);
                    value_t::stats_t::mark_used(object);
                }
                return *found;
            }
            if (ctx.is_get_stats) {
                value_t::stats_t::mark_used(object);
            }
            return mk_val<value_undefined>("object_property");
        }
        if (is_val<value_undefined>(object)) {
            return mk_val<value_undefined>("object_property");
        }
        // Other types only have builtins (already checked above).
        if (ctx.is_get_stats) {
            value_t::stats_t::mark_used(object);
        }
        return mk_val<value_undefined>("object_property");
    }

    JJ_DEBUG("Member expression on object type %s, property type %s", object->type().c_str(), property->type().c_str());

    if (property->is_undefined()) {
        JJ_DEBUG("%s", "Member expression property is undefined, returning undefined");
        return mk_val<value_undefined>("object_property");
    }

    ensure_key_type_allowed(property);

    value val;
    if (is_val<value_undefined>(object)) {
        JJ_DEBUG("%s", "Accessing property on undefined object, returning undefined");
        return mk_val<value_undefined>("object_property");

    } else if (auto * obj = cast_val<value_object>(object)) {
        if (value * found = obj->find_key(property)) {
            val = *found;
        } else if (value builtin = try_builtin_func_opt(ctx, property->as_string().str(), object)) {
            val = std::move(builtin);
        } else {
            val = mk_val<value_undefined>("object_property");
        }
        JJ_DEBUG("Accessed property value, got type: %s", val->type().c_str());

    } else if (is_val<value_array>(object) || is_val<value_string>(object)) {
        if (is_val<value_int>(property)) {
            int64_t index = property->as_int();
            JJ_DEBUG("Accessing %s index %d", object->type().c_str(), (int)index);
            if (is_val<value_array>(object)) {
                auto & arr = object->as_array();
                if (index < 0) {
                    index += static_cast<int64_t>(arr.size());
                }
                if (index >= 0 && index < static_cast<int64_t>(arr.size())) {
                    val = arr[index];
                }
            } else { // value_string
                auto str = object->as_string().str();
                if (index < 0) {
                    index += static_cast<int64_t>(str.size());
                }
                if (index >= 0 && index < static_cast<int64_t>(str.size())) {
                    auto ch = mk_val<value_string>(std::string(1, str[index]));
                    ch->val_str.mark_input_based_on(object->as_string());
                    val = std::move(ch);
                }
            }
            if (!val) {
                val = mk_val<value_undefined>("object_property");
            }

        } else if (is_val<value_string>(property)) {
            auto key = property->as_string().str();
            JJ_DEBUG("Accessing %s built-in '%s'", is_val<value_array>(object) ? "array" : "string", key.c_str());
            val = try_builtin_func(ctx, key, object, true);

        } else {
            throw std::runtime_error("Cannot access property with non-string/non-number: got " + property->type());
        }
    } else {
        if (!is_val<value_string>(property)) {
            throw std::runtime_error("Cannot access property with non-string: got " + property->type());
        }
        auto key = property->as_string().str();
        val = try_builtin_func(ctx, key, object, true);
    }

    if (ctx.is_get_stats && val && object && property) {
        value_t::stats_t::mark_used(val);
        value_t::stats_t::mark_used(object);
        value_t::stats_t::mark_used(property);
        if (is_val<value_int>(property)) {
            object->stats.op_flags |= value_t::stats_t::OP_ARRAY_ACCESS;
        }
    }

    return val;
}

value call_expression::execute_impl(context & ctx) {
    // gather arguments
    func_args args(ctx);
    for (auto & arg_stmt : this->args) {
        if (is_stmt<spread_expression>(arg_stmt)) {
            auto * spread = cast_stmt<spread_expression>(arg_stmt);
            auto spread_val = spread->argument->execute(ctx);
            if (spread->is_kwargs) {
                if (!is_val<value_object>(spread_val)) {
                    throw std::runtime_error("Cannot unpack non-object with **: got " + spread_val->type());
                }
                for (const auto & kv : spread_val->as_ordered_object()) {
                    if (!is_val<value_string>(kv.first)) {
                        throw std::runtime_error("Keyword argument keys unpacked with ** must be strings");
                    }
                    args.push_back(mk_val<value_kwarg>(kv.first->as_string().str(), kv.second));
                }
            } else {
                if (!is_val<value_array>(spread_val)) {
                    throw std::runtime_error("Cannot unpack non-array with *: got " + spread_val->type());
                }
                for (const auto & item : spread_val->as_array()) {
                    args.push_back(item);
                }
            }
            continue;
        }
        auto arg_val = arg_stmt->execute(ctx);
        JJ_DEBUG("  Argument type: %s", arg_val->type().c_str());
        args.push_back(arg_val);
    }
    // execute callee
    value callee_val = callee->execute(ctx);
    if (!is_val<value_func>(callee_val)) {
        throw std::runtime_error("Callee is not a function: got " + callee_val->type());
    }
    auto * callee_func = cast_val<value_func>(callee_val);
    JJ_DEBUG("Calling function '%s' with %zu arguments", callee_func->name.c_str(), args.count());
    return callee_func->invoke(args);
}

value keyword_argument_expression::execute_impl(context & ctx) {
    if (!is_stmt<identifier>(key)) {
        throw std::runtime_error("Keyword argument key must be identifiers");
    }

    std::string k = cast_stmt<identifier>(key)->val;
    JJ_DEBUG("Keyword argument expression key: %s, value: %s", k.c_str(), val->type().c_str());

    value v = val->execute(ctx);
    JJ_DEBUG("Keyword argument value executed, type: %s", v->type().c_str());

    return mk_val<value_kwarg>(k, v);
}

std::string runtime::debug_dump_program(const program & prog, const std::string & src) {
    std::ostringstream oss;
    size_t lvl = 0;
    context ctx;
    ctx.src.reset(new std::string(src));

    auto indent = [](size_t lvl) -> std::string {
        return std::string(lvl * 2, ' ');
    };

    ctx.visitor = [&](bool is_leaf, statement * node, std::vector<visitor_pair> children) {
        oss << indent(lvl) << node->type() << ":\n";
        lvl++;
        if (is_leaf) {
            const auto & pos = node->pos;
            oss << indent(lvl) << "(leaf) at " << get_line_col(src, pos) << " in source:\n";
            std::string snippet = peak_source(src, pos);
            string_replace_all(snippet, "\n", "\n" + indent(lvl));
            oss << indent(lvl) << snippet << "\n";
        } else {
            for (auto & [label, children_vec] : children) {
                oss << indent(lvl) << label << ":\n";
                lvl++;
                if (children_vec.empty()) {
                    oss << indent(lvl) << "<empty>\n\n";
                } else {
                    for (auto * child : children_vec) {
                        if (!child) {
                            continue;
                        }
                        child->visit(ctx);
                    }
                }
                lvl--;
            }
        }
        lvl--;
    };

    for (const auto & stmt : prog.body) {
        stmt->visit(ctx);
    }

    return oss.str();
}

} // namespace jinja
