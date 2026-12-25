"""Public math benchmark probe: literal versus source-reference expressions.

No eval, exec or arbitrary model-produced code. All scores are exact rational
arithmetic. This is separate from the C output-head/decision experiments.
"""
import ast
import json
import math
import operator
import re
from fractions import Fraction


NUM = re.compile(r"(?<![\w.])-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?![\w.])")
FINAL = re.compile(r"(?:^|\n)\s*FINAL:\s*\$?(-?[\d,]+(?:\.\d+)?(?:/\d+)?)\s*\.?\s*$", re.I)


def references(question):
    return {f"n{i}": Fraction(hit.group().replace(",", ""))
            for i, hit in enumerate(NUM.finditer(question))}


def parse_final(text):
    match = FINAL.search(text.strip())
    if not match:
        raise ValueError("Missing explicit FINAL number")
    return Fraction(match[1].replace(",", ""))


def parse_gold(answer):
    return Fraction(answer.rsplit("####", 1)[1].strip().replace(",", ""))


def expression(text):
    text = text.strip()
    fence = re.fullmatch(r"```(?:python|text)?\s*\n?(.*?)\s*```", text, re.S | re.I)
    if fence:
        text = fence[1].strip()
    if text.startswith("FINAL:"):
        text = text[6:].strip()
    if not text or len(text) > 2048:
        raise ValueError("Expression size")
    return text


def evaluate(text, env=None, memoize=False):
    """Return exact value and evaluated arithmetic nodes.

    CSE shares identical, successfully evaluated subtrees. It never uses an
    unverified rewrite that could conceal a division-by-zero error.
    """
    src = expression(text)
    env = {} if env is None else env
    tree = ast.parse(src, mode="eval")
    if sum(1 for _ in ast.walk(tree)) > 128:
        raise ValueError("Too many syntax nodes")
    cache = {}
    operations = 0

    def bounded(value):
        value = Fraction(value)
        if max(value.numerator.bit_length(), value.denominator.bit_length()) > 256:
            raise ValueError("Arithmetic size")
        return value

    def visit(node):
        nonlocal operations
        key = ast.get_source_segment(src, node)
        if key is None:
            raise ValueError("Missing source segment")
        if memoize and key in cache:
            return cache[key]
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            # Reject hex, exponent notation, underscores and float rounding.
            raw = ast.get_source_segment(src, node)
            if raw is None or not re.fullmatch(r"\d+(?:\.\d+)?", raw):
                raise ValueError("Unsupported numeric literal")
            value = Fraction(raw)
        elif isinstance(node, ast.Name) and node.id in env:
            value = env[node.id]
        elif isinstance(node, ast.UnaryOp) and type(node.op) in (ast.USub, ast.UAdd):
            value = visit(node.operand)
            if isinstance(node.op, ast.USub):
                operations += 1
                value = -value
        elif isinstance(node, ast.BinOp) and type(node.op) in (
                ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod):
            fn = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
                  ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
                  ast.Mod: operator.mod}[type(node.op)]
            operations += 1
            value = fn(visit(node.left), visit(node.right))
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and (
            node.func.id in ("ceil", "floor")) and len(node.args) == 1 and not node.keywords:
            operations += 1
            value = (math.ceil if node.func.id == "ceil" else math.floor)(visit(node.args[0]))
        else:
            raise ValueError("Unsupported expression")
        value = bounded(value)
        if memoize:
            cache[key] = value
        return value

    return visit(tree.body), operations


def prompts(question):
    env = references(question)
    mapping = ", ".join(f"{k}={v}" for k, v in env.items())
    base = "Solve the following math word problem.\n" + question
    return env, {
        "direct": base + "\nGive only FINAL: followed by the numerical answer. Example: FINAL: 14",
        "text": base + "\nUse concise exact calculations and end with FINAL: <number>. Example: 3*4+2=14. FINAL: 14",
        "literal": base + ("\nReturn one arithmetic expression only, not a calculated answer or prose. "
                           "Use + - * / // %, parentheses, ceil(x), floor(x), and numbers. "
                           "Example for three boxes of four plus two: 3*4+2"),
        "reference": base + ("\nReturn one arithmetic expression only, not a calculated answer or prose. "
                             "Use the same arithmetic operators and numeric constants as needed. "
                             "Refer to indexed source quantities instead of copying them when possible. "
                             "Example quantities n0=3,n1=4,n2=2: n0*n1+n2. "
                             "Quantities in this problem: " + mapping),
    }


def score(mode, output, env, gold):
    result = {"valid": False, "correct": False, "answer": None,
              "eager_ops": None, "optimized_ops": None}
    try:
        if mode in ("direct", "text"):
            value = parse_final(output)
        else:
            variables = env if mode == "reference" else {}
            value, eager = evaluate(output, variables)
            optimized, fused = evaluate(output, variables, memoize=True)
            if value != optimized:
                raise RuntimeError("CSE changed exact value")
            result.update(eager_ops=eager, optimized_ops=fused)
        result.update(valid=True, correct=value == gold, answer=str(value))
    except (ValueError, SyntaxError, ZeroDivisionError, OverflowError):
        pass
    return result


def self_test():
    assert references("2.5 cups, 1,000 dollars and -4 degrees") == {
        "n0": Fraction(5, 2), "n1": Fraction(1000), "n2": Fraction(-4)}
    assert evaluate("(n0*n1)+(n0*n1)", {"n0": Fraction(3), "n1": Fraction(4)}) == (24, 3)
    assert evaluate("(n0*n1)+(n0*n1)", {"n0": Fraction(3), "n1": Fraction(4)}, True) == (24, 2)
    assert evaluate("0.1+0.2")[0] == Fraction(3, 10)
    assert evaluate("0.10000000000000001-0.1", memoize=True)[0] == Fraction(1,10**17)
    assert evaluate("ceil(7/3)")[0] == 3
    assert parse_final("work\nFINAL: 1,234") == 1234
    for bad in ["__import__('os')", "2**100", "1/0", "True", "[1,2]", "1e10", "0x12"]:
        assert not score("literal", bad, {}, Fraction(0))["valid"]
    print("Expression executor self-test passed.")


if __name__ == "__main__":
    self_test()
