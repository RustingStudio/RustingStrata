"""Check the returned function on a small Python subset without running generated code."""

import ast
import operator


class Returned(Exception):
    pass


class Break(Exception):
    pass


class Continue(Exception):
    pass


class Lookup:
    def __init__(self, function, keys):
        self.function = function
        self.env = {"registry": iter(["# mod_a checksum=ab12 enabled=true",
                                      "# mod_b checksum=cd34 enabled=true",
                                      "# mod_a checksum=ef56 enabled=true"]), "keys": keys}
        self.budget = 10000

    def tick(self):
        self.budget -= 1
        if self.budget < 0:
            raise ValueError("Operation budget exceeded")

    def expr(self, node):
        self.tick()
        if isinstance(node, ast.Name):
            if node.id not in self.env:
                raise ValueError(f"Undefined variable: {node.id}")
            return self.env[node.id]
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.List):
            return [self.expr(item) for item in node.elts]
        if isinstance(node, ast.Dict):
            return {self.expr(k): self.expr(v) for k, v in zip(node.keys, node.values)}
        if isinstance(node, ast.Subscript):
            return self.expr(node.value)[self.expr(node.slice)]
        if isinstance(node, ast.Slice):
            return slice(*(None if x is None else self.expr(x) for x in (node.lower, node.upper, node.step)))
        if isinstance(node, ast.IfExp):
            return self.expr(node.body if self.expr(node.test) else node.orelse)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return not self.expr(node.operand)
        if isinstance(node, ast.Compare) and len(node.ops) == 1:
            ops = {ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt,
                   ast.GtE: operator.ge, ast.IsNot: operator.is_not, ast.In: lambda a, b: a in b,
                   ast.NotIn: lambda a, b: a not in b}
            if type(node.ops[0]) in ops:
                return ops[type(node.ops[0])](self.expr(node.left), self.expr(node.comparators[0]))
        if isinstance(node, ast.BoolOp):
            for value in node.values:
                result = self.expr(value)
                if isinstance(node.op, ast.And) and not result or isinstance(node.op, ast.Or) and result:
                    break
            return result
        if isinstance(node, ast.Call) and not node.keywords:
            args = [self.expr(arg) for arg in node.args]
            if isinstance(node.func, ast.Name) and node.func.id == "len" and len(args) == 1:
                return len(args[0])
            if isinstance(node.func, ast.Attribute) and node.func.attr in ("split", "startswith"):
                value = self.expr(node.func.value)
                if type(value) is str:
                    return getattr(value, node.func.attr)(*args)
        if isinstance(node, ast.ListComp) and len(node.generators) == 1:
            loop = node.generators[0]
            if isinstance(loop.target, ast.Name) and not loop.ifs and not loop.is_async:
                name = loop.target.id
                previous = self.env.copy()
                try:
                    result = []
                    for item in self.expr(loop.iter):
                        self.env[name] = item
                        result.append(self.expr(node.elt))
                    return result
                finally:
                    self.env = previous
        raise ValueError(f"Unsupported expression: {ast.dump(node)[:120]}")

    def block(self, statements):
        for node in statements:
            self.tick()
            if isinstance(node, ast.Assign) and len(node.targets) == 1:
                target = node.targets[0]
                value = self.expr(node.value)
                if isinstance(target, ast.Name):
                    self.env[target.id] = value
                elif isinstance(target, ast.Subscript):
                    self.expr(target.value)[self.expr(target.slice)] = value
                else:
                    raise ValueError("Unsupported assignment")
            elif isinstance(node, ast.If):
                self.block(node.body if self.expr(node.test) else node.orelse)
            elif isinstance(node, ast.For) and isinstance(node.target, ast.Name) and not node.orelse:
                for value in self.expr(node.iter):
                    self.tick()
                    self.env[node.target.id] = value
                    try:
                        self.block(node.body)
                    except Continue:
                        continue
                    except Break:
                        break
            elif isinstance(node, ast.Continue):
                raise Continue()
            elif isinstance(node, ast.Break):
                raise Break()
            elif isinstance(node, ast.Return):
                raise Returned(self.expr(node.value))
            elif isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call):
                call = node.exc
                if not isinstance(call.func, ast.Name) or call.func.id != "KeyError" or call.keywords or node.cause:
                    raise ValueError("Unsupported raise statement")
                raise KeyError(*(self.expr(arg) for arg in call.args))
            elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
                call = node.value
                if (not isinstance(call.func, ast.Attribute) or call.func.attr != "append"
                        or len(call.args) != 1 or call.keywords):
                    raise ValueError("Unsupported expression statement")
                items = self.expr(call.func.value)
                if not isinstance(items, list):
                    raise ValueError("Expected a list")
                items.append(self.expr(call.args[0]))
            else:
                raise ValueError(f"Unsupported statement: {type(node).__name__}")

    def evaluate(self):
        try:
            self.block(self.function.body)
        except Returned as result:
            return result.args[0]
        raise ValueError("Missing return")


def check(response):
    if response["finish"] != "stop" or response["tool_calls"]:
        raise ValueError("Expected code in a completed assistant message")
    code = response["content"].strip()
    if code.startswith("```python\n") and code.endswith("\n```"):
        code = code[len("```python\n"):-len("\n```")]
        if "\n```" in code:
            raise ValueError("Expected one code block; the answer contains additional Markdown")
    tree = ast.parse(code)
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        raise ValueError("Expected one function")
    fn = tree.body[0]
    args = fn.args
    if (fn.name != "lookup_checksums" or [a.arg for a in args.args] != ["registry", "keys"]
            or args.posonlyargs or args.vararg or args.kwarg or args.kwonlyargs or args.defaults or fn.decorator_list):
        raise ValueError("Unexpected function signature")
    observed = Lookup(fn, ["mod_b", "mod_a", "mod_b"]).evaluate()
    if observed != ["cd34", "ef56", "cd34"]:
        raise ValueError(f"Wrong ordering or duplicate handling: {observed!r}")
    try:
        Lookup(fn, ["missing"]).evaluate()
    except KeyError:
        return
    raise ValueError("Missing key did not raise KeyError")
