import ast
import datetime
import json
import os
import re

class Logger:
    @staticmethod
    def log(message, log_dir="."):
        # Create the log directory when it does not exist.
        if os.path.isfile(log_dir):
            raise NotADirectoryError(f"logging path is a file, not a directory: {log_dir}")
        os.makedirs(log_dir, exist_ok=True)
        if not os.path.isdir(log_dir):
            raise NotADirectoryError(f"logging path is not a directory: {log_dir}")
        date_str = datetime.datetime.now().strftime("%Y-%m-%d")
        filepath = os.path.join(log_dir, f"{date_str}-lml.log")
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(filepath, "a", encoding="utf-8") as stream:
            stream.write(f"[{timestamp}] {message}\n")


_CODE_FENCE = re.compile(r"```[ \t]*([A-Za-z0-9_+-]*)[ \t]*\r?\n(.*?)```", re.DOTALL)
_UNCLOSED_PYTHON_FENCE = re.compile(
    r"```[ \t]*(?:python3?|py)?[ \t]*\r?\n(.*)\Z", re.DOTALL | re.IGNORECASE
)
_PYTHON_FENCE_LANGS = {"python", "python3", "py"}


def extract_code(text):
    # Prefer a python-labelled fence, then an unlabelled one. A response cut off
    # by the token limit has an opening fence but no closing one.
    blocks = _CODE_FENCE.findall(text)
    for lang, body in blocks:
        if lang.lower() in _PYTHON_FENCE_LANGS:
            return body.strip()
    for lang, body in blocks:
        if not lang:
            return body.strip()
    if not blocks:
        unclosed = _UNCLOSED_PYTHON_FENCE.search(text)
        if unclosed:
            return unclosed.group(1).strip()
    return text.strip()


def truncate_for_prompt(value, max_chars=500, max_items=20):
    # Shrink long strings and lists so sample rows cannot overflow a model's context.
    if isinstance(value, str):
        if len(value) <= max_chars:
            return value
        return value[:max_chars] + f"... [truncated {len(value) - max_chars} chars]"
    if isinstance(value, list):
        items = [truncate_for_prompt(item, max_chars, max_items) for item in value[:max_items]]
        if len(value) > max_items:
            items.append(f"... [{len(value) - max_items} more items]")
        return items
    if isinstance(value, dict):
        return {key: truncate_for_prompt(item, max_chars, max_items) for key, item in value.items()}
    return value


def _reject_nonfinite_json_constant(value):
    # Python's json module accepts NaN/Infinity by default; reject them for engine data.
    raise ValueError(f"JSON constant {value!r} is not allowed.")


def extract_json(text):
    # Decode the first JSON object in a model response, ignoring any prose after it.
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    start = cleaned.find("{")
    if start < 0:
        raise ValueError("The AI response did not contain a JSON object.")
    result, _ = json.JSONDecoder(parse_constant=_reject_nonfinite_json_constant).raw_decode(
        cleaned, start
    )
    if not isinstance(result, dict):
        raise ValueError("The AI response JSON must be an object.")
    return result


def coerce_positive_number(value, name="value"):
    # Accept ints/floats or numeric strings. Reject bools, NaN, and non-numeric junk.
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number, not a boolean.")
    if isinstance(value, str):
        value = value.strip().rstrip("Bb")
        try:
            value = float(value)
        except ValueError as exc:
            raise ValueError(f"{name} must be numeric.") from exc
    if not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be numeric.")
    if value != value or value in (float("inf"), float("-inf")):  # NaN/Inf
        raise ValueError(f"{name} must be a finite number.")
    return value


def coerce_string_list(value):
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        return [item if isinstance(item, str) else str(item) for item in value]
    return [str(value)]


# ---------------------------------------------------------------------------
# Generated-code validation
#
# This is an ALLOWLIST-first static check: anything not explicitly known to be
# safe is rejected. It is still only a first filter, not a sandbox. Paths that
# generated code writes to cannot be proven statically, so run the script in an
# isolated environment (bwrap / container, no network) as the real boundary.
# ---------------------------------------------------------------------------

MAX_CODE_CHARS = 100_000

# Never importable, even if the caller lists them in allowed_imports.
HARD_BLOCKED_MODULES = frozenset({
    "subprocess", "socket", "shutil", "ctypes", "sys", "importlib", "builtins",
    "pickle", "marshal", "multiprocessing", "signal", "pty", "runpy", "code",
    "codeop", "urllib", "http", "ftplib", "smtplib", "telnetlib", "requests",
    "httpx", "aiohttp", "webbrowser", "asyncio", "pip", "setuptools",
    # Extra interpreter / OS escape hatches.
    "posix", "nt", "_posixsubprocess", "site", "sysconfig", "resource",
    "fcntl", "pwd", "grp", "spwd", "syslog", "gc", "inspect",
    "commands", "popen2", "antigravity",
})

# Builtins that may not be referenced at all (not just called).
FORBIDDEN_NAMES = frozenset({
    "eval", "exec", "compile", "__import__", "breakpoint", "globals", "locals",
    "vars", "input", "__builtins__", "getattr", "setattr", "delattr",
    "exit", "quit", "help", "copyright", "credits", "license", "memoryview",
})

# Attribute names rejected on ANY object (we cannot infer types statically).
# Note: "remove" also rejects list.remove(); acceptable for generated scripts.
FORBIDDEN_ATTRS = frozenset({
    # process execution / replacement
    "system", "popen", "startfile", "fork", "forkpty", "kill", "killpg",
    "execl", "execle", "execlp", "execlpe", "execv", "execve", "execvp", "execvpe",
    "spawnl", "spawnle", "spawnlp", "spawnlpe", "spawnv", "spawnve", "spawnvp",
    "spawnvpe", "posix_spawn", "posix_spawnp",
    # destructive / permission-changing filesystem operations
    "remove", "removedirs", "rmdir", "unlink", "rename", "renames", "rmtree",
    "chmod", "chown", "lchown", "chroot", "symlink", "link", "symlink_to",
    "hardlink_to",
    # modules reachable as attributes of allowed libraries (escape hatches)
    "os", "sys", "subprocess", "builtins", "importlib", "shutil", "socket",
    "ctypes", "pickle", "marshal", "multiprocessing", "cpp_extension", "hub",
    "package", "distributed",
    # network / remote uploads
    "push_to_hub", "hf_hub_download", "snapshot_download", "upload_file",
    "upload_folder", "create_repo", "login",
})

# Dunder attributes that are harmless; every other dunder access is rejected.
# Explicit __setitem__/__delitem__ is rejected; normal `d[k] = v` still works.
SAFE_DUNDER_ATTRS = frozenset({
    "__init__", "__name__", "__file__", "__class__", "__len__", "__getitem__",
    "__call__", "__enter__", "__exit__", "__iter__", "__next__",
    "__post_init__", "__doc__", "__version__", "__str__", "__repr__", "__eq__",
    "__hash__",
})

# `import os` is permitted only for these members (reading, mkdir, paths).
OS_SAFE_ATTRS = frozenset({
    "path", "makedirs", "mkdir", "listdir", "getcwd", "environ", "getenv", "sep",
    "linesep", "pathsep", "curdir", "pardir", "cpu_count", "fspath", "fsencode",
    "fsdecode", "walk", "scandir", "stat", "getpid", "name", "devnull", "access",
    "R_OK", "W_OK", "X_OK", "F_OK", "PathLike",
})

# os.environ may be read, but not mutated (env changes affect the process and children).
ENVIRON_MUTATORS = frozenset({
    "clear", "update", "pop", "popitem", "setdefault", "copy",
    "__setitem__", "__delitem__",
})

# Fully qualified callables / attributes that load pickles or pull remote code.
FORBIDDEN_DOTTED_NAMES = frozenset({
    "torch.load",
    "torch.jit.load",
    "torch.serialization.load",
    "torch.hub.load",
    "torch.utils.cpp_extension.load",
    "torch.utils.cpp_extension.load_inline",
    "torch.package.PackageImporter",
})

# "{0.__class__.__init__.__globals__}" style str.format attribute traversal.
_FORMAT_TRAVERSAL = re.compile(r"\{[^{}]*[.\[][^{}]*__")


class CodeValidationError(ValueError):
    """Raised when generated code breaks policy. `.violations` lists every finding."""

    def __init__(self, violations):
        self.violations = list(violations)
        super().__init__("Generated code rejected:\n- " + "\n- ".join(self.violations))


def _is_unsafe_dunder(name):
    return name.startswith("__") and name.endswith("__") and name not in SAFE_DUNDER_ATTRS


def _is_truthy_or_dynamic(node):
    # True unless the keyword value is the literal constant False/None.
    return not (isinstance(node, ast.Constant) and node.value in (False, None))


def _module_parts_forbidden(module):
    # Only nested segments use FORBIDDEN_ATTRS: the top name "os" is a normal allowed
    # import, but "torch.hub" / "torch.utils.cpp_extension" must still be rejected.
    parts = module.split(".")
    bad = []
    for index, part in enumerate(parts):
        if part in HARD_BLOCKED_MODULES:
            bad.append(part)
        elif index > 0 and part in FORBIDDEN_ATTRS:
            bad.append(part)
    return bad


def validate_generated_python(code, allowed_imports):
    # Syntax + allowlist policy checks before generated code is executed.
    # Returns True when clean; otherwise raises CodeValidationError (a ValueError)
    # listing every violation, which can be fed back to the generator for a retry.
    if not isinstance(code, str) or not code.strip():
        raise CodeValidationError(["Generated code is empty."])
    if len(code) > MAX_CODE_CHARS:
        raise CodeValidationError([f"Generated code is too long ({len(code)} chars)."])
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError, MemoryError) as exc:
        raise CodeValidationError([f"Code could not be parsed: {exc}"]) from exc

    allowed = {str(name).split(".")[0] for name in allowed_imports}
    violations = []

    def flag(node, message):
        violations.append(f"line {getattr(node, 'lineno', '?')}: {message}")

    parents = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parents[child] = parent

    # Pass 1: imports. Track the fully qualified name each local name is bound to,
    # so `from torch import load as l` is still seen as `torch.load`.
    aliases = {}
    os_aliases = set()
    environ_aliases = set()

    def check_module(node, top):
        if top in HARD_BLOCKED_MODULES:
            flag(node, f"import of '{top}' is never allowed")
        elif top not in allowed:
            flag(node, f"import of disallowed module '{top}'")

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                check_module(node, top)
                for part in _module_parts_forbidden(alias.name):
                    flag(node, f"import of '{alias.name}' is not allowed ({part})")
                bound = alias.asname or top
                aliases[bound] = alias.name if alias.asname else top
                # `import os` / bare `import os.path` bind the name `os`.
                # `import os.path as osp` does not put osp in os_aliases.
                if alias.name == "os" or (alias.name.startswith("os.") and alias.asname is None):
                    os_aliases.add(bound)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                flag(node, "relative imports are not allowed")
                continue
            module = node.module or ""
            top = module.split(".")[0]
            check_module(node, top)
            for part in _module_parts_forbidden(module):
                flag(node, f"import from '{module}' is not allowed ({part})")
            for alias in node.names:
                if alias.name == "*":
                    flag(node, "star imports are not allowed")
                    continue
                full_name = f"{module}.{alias.name}" if module else alias.name
                aliases[alias.asname or alias.name] = full_name
                if full_name in FORBIDDEN_DOTTED_NAMES or alias.name in FORBIDDEN_ATTRS or alias.name in FORBIDDEN_NAMES:
                    flag(node, f"importing '{full_name}' is not allowed")
                if module == "os" and alias.name not in OS_SAFE_ATTRS:
                    flag(node, f"'from os import {alias.name}' is not allowed")
                if module == "os" and alias.name == "environ":
                    environ_aliases.add(alias.asname or alias.name)

    def dotted_name(node):
        parts = []
        while isinstance(node, ast.Attribute):
            parts.append(node.attr)
            node = node.value
        if isinstance(node, ast.Name):
            parts.append(aliases.get(node.id, node.id))
            return ".".join(reversed(parts))
        return None

    def is_environ_node(node):
        if isinstance(node, ast.Name) and node.id in environ_aliases:
            return True
        if isinstance(node, ast.Attribute) and node.attr == "environ":
            if isinstance(node.value, ast.Name) and node.value.id in os_aliases:
                return True
        return False

    # Pass 2: names, attributes, calls, string constants.
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            if node.id in FORBIDDEN_NAMES:
                flag(node, f"use of '{node.id}' is not allowed")
            parent = parents.get(node)
            if node.id in os_aliases and isinstance(node.ctx, ast.Load):
                if not (isinstance(parent, ast.Attribute) and parent.value is node):
                    flag(node, "the 'os' module may only be used via attribute access")

        elif isinstance(node, ast.Attribute):
            if node.attr in FORBIDDEN_ATTRS:
                flag(node, f"use of attribute '{node.attr}' is not allowed")
            if _is_unsafe_dunder(node.attr):
                flag(node, f"access to '{node.attr}' is not allowed")
            if (
                isinstance(node.value, ast.Name)
                and node.value.id in os_aliases
                and node.attr not in OS_SAFE_ATTRS
            ):
                flag(node, f"'os.{node.attr}' is not allowed")
            full = dotted_name(node)
            if full in FORBIDDEN_DOTTED_NAMES:
                flag(node, f"use of '{full}' is not allowed")
            if is_environ_node(node.value) and node.attr in ENVIRON_MUTATORS:
                flag(node, "os.environ may be read but not mutated")

        elif isinstance(node, ast.Subscript):
            if is_environ_node(node.value) and isinstance(node.ctx, (ast.Store, ast.Del)):
                flag(node, "os.environ may be read but not mutated")

        elif isinstance(node, ast.Call):
            # Ban **kwargs: trust_remote_code=True can be hidden inside a dict splat.
            for keyword in node.keywords:
                if keyword.arg is None:
                    flag(node, "star-kwargs (**) are not allowed")
                elif keyword.arg in {"trust_remote_code", "push_to_hub"} and _is_truthy_or_dynamic(keyword.value):
                    flag(node, f"keyword '{keyword.arg}' must be the literal False")

            full = dotted_name(node.func)
            if full in FORBIDDEN_DOTTED_NAMES:
                flag(node, f"call to '{full}' is not allowed")

            # pathlib.Path.replace(target) takes one argument; str.replace needs two.
            # Generated training code may use str.replace, so only the one-arg form is blocked.
            if (
                isinstance(node.func, ast.Attribute)
                and node.func.attr == "replace"
                and len(node.args) == 1
                and not node.keywords
            ):
                flag(node, "one-argument .replace() (pathlib filesystem replace) is not allowed")

        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if _FORMAT_TRAVERSAL.search(node.value):
                flag(node, "format string with attribute/index traversal is not allowed")

    if violations:
        raise CodeValidationError(violations)
    return True
