#!/usr/bin/env python3
"""Generate and validate plain-Markdown sibling math specification files."""

import argparse
import ast
import inspect
import pathlib
import re
import sys

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
CONFIG_PY = ROOT_DIR / "xworlds" / "config.py"
TARGETS = (
    (ROOT_DIR / "xworlds" / "microlensing_math.py", ROOT_DIR / "xworlds" / "microlensing_math.md"),
    (ROOT_DIR / "xworlds" / "transit_math.py", ROOT_DIR / "xworlds" / "transit_math.md"),
)

MAX_BLOCK_LINE_WIDTH = 52
BANNED_WORDS_RE = re.compile(
    r"\b(powerful|robust|cutting-edge|seamless|comprehensive|leverage|ai|llm|chatbot)\b",
    re.IGNORECASE,
)
DISALLOWED_LATEX_RE = re.compile(
    r"(\$\$|\$|\\frac|\\mathrm|\\sqrt|\\sum|\\left|\\right|\\langle|\\rangle|\\Delta|\\sigma|\\mathcal)"
)


def _extract_ast_data(py_path: pathlib.Path):
    """Parse module constants, function signatures, and MATH_SPEC from Python AST."""
    source = py_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(py_path))

    constants = {}
    functions = {}
    math_spec = None

    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name == "MATH_SPEC":
                math_spec = ast.literal_eval(node.value)
            elif name.isupper():
                try:
                    constants[name] = ast.literal_eval(node.value)
                except Exception:
                    pass
        elif isinstance(node, ast.FunctionDef):
            arg_names = [a.arg for a in node.args.args]
            functions[node.name] = arg_names

    return constants, functions, math_spec


def _format_value(val):
    """Format an extracted AST scalar constant cleanly."""
    if isinstance(val, bool):
        return "True" if val else "False"
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        return repr(val)
    return str(val)


def _validate_block_lines(block_lines, context_label: str):
    """Enforce the 52-character width ceiling inside fenced text blocks."""
    for line in block_lines:
        if len(line) > MAX_BLOCK_LINE_WIDTH:
            raise ValueError(
                f"Block line exceeds {MAX_BLOCK_LINE_WIDTH} chars ({len(line)}) in {context_label}: {line}"
            )


def _render_markdown(py_path: pathlib.Path, config_consts: dict) -> str:
    """Render plain-Markdown specification with Unicode math blocks and bullet lists."""
    mod_consts, functions, spec = _extract_ast_data(py_path)
    if not isinstance(spec, dict):
        raise ValueError(f"Missing MATH_SPEC dictionary in {py_path}")

    for flow_fn in spec.get("flow_functions", []):
        if flow_fn not in functions:
            raise ValueError(f"Flow function '{flow_fn}' does not exist in {py_path}")

    lines = []
    title = inspect.cleandoc(str(spec["title"]))
    lines.append(f"# {title}")
    lines.append("")

    # Section 2: Execution Flow (Unicode text flowchart)
    lines.append("## Execution Flow")
    lines.append("")
    lines.append("```text")
    flow_lines = [line.rstrip() for line in spec["flow_lines"]]
    _validate_block_lines(flow_lines, f"{py_path.name}:Execution Flow")
    lines.extend(flow_lines)
    lines.append("```")
    lines.append("")

    # Section 3: Equations and Function Reference
    lines.append("## Equations and Function Reference")
    lines.append("")
    for sec in spec["sections"]:
        fn_name = sec["func"]
        if fn_name not in functions:
            raise ValueError(f"Function '{fn_name}' referenced in MATH_SPEC does not exist in {py_path}")
        sig_args = ", ".join(functions[fn_name])
        lines.append(f"### `{fn_name}({sig_args})`")
        lines.append("")
        lines.append(inspect.cleandoc(sec["purpose"]))
        lines.append("")
        for eq in sec["equations"]:
            eq_lines = [eq_line.rstrip() for eq_line in eq.splitlines()]
            _validate_block_lines(eq_lines, f"{py_path.name}:{fn_name}")
            lines.append("```text")
            lines.extend(eq_lines)
            lines.append("```")
            lines.append("")
        if sec.get("variables"):
            for sym, unit, desc in sec["variables"]:
                lines.append(f"- **{sym}** ({unit}): {desc}")
            lines.append("")

    # Section 4: Active Parameters and Thresholds
    lines.append("## Active Parameters and Thresholds")
    lines.append("")
    for param_key, sym, unit, desc in spec["parameters"]:
        if param_key.startswith("config."):
            attr_name = param_key.split(".", 1)[1]
            if attr_name not in config_consts:
                raise ValueError(f"Constant '{param_key}' not found in {CONFIG_PY}")
            raw_val = config_consts[attr_name]
        else:
            if param_key not in mod_consts:
                raise ValueError(f"Constant '{param_key}' not found in {py_path}")
            raw_val = mod_consts[param_key]
        val_str = _format_value(raw_val)
        lines.append(f"- **{param_key}** (`{sym}`) = `{val_str}` {unit} — {desc}")
    lines.append("")

    # Section 5: Model Scope
    lines.append("## Model Scope")
    lines.append("")
    lines.append("### Implemented Effects")
    lines.append("")
    for item in spec["model_scope"]["implemented"]:
        lines.append(f"- {item}")
    lines.append("")
    lines.append("### Unmodeled Physical Effects")
    lines.append("")
    for item in spec["model_scope"]["unmodeled"]:
        lines.append(f"- {item}")
    lines.append("")

    rendered = "\n".join(lines)
    bad_match = BANNED_WORDS_RE.search(rendered)
    if bad_match:
        raise ValueError(f"Disallowed non-technical term '{bad_match.group(0)}' in {py_path} spec")
    latex_match = DISALLOWED_LATEX_RE.search(rendered)
    if latex_match:
        raise ValueError(f"Disallowed LaTeX token '{latex_match.group(0)}' in {py_path} spec")
    return rendered


def sync_all(check_only: bool = False) -> int:
    """Generate or verify sibling math specification files."""
    config_consts, _, _ = _extract_ast_data(CONFIG_PY)
    out_of_sync = []

    for py_path, md_path in TARGETS:
        expected = _render_markdown(py_path, config_consts)
        if check_only:
            if not md_path.is_file():
                out_of_sync.append(str(md_path.relative_to(ROOT_DIR)))
            else:
                current = md_path.read_text(encoding="utf-8")
                if current != expected:
                    out_of_sync.append(str(md_path.relative_to(ROOT_DIR)))
        else:
            md_path.write_text(expected, encoding="utf-8")
            print(f"Synced {md_path.relative_to(ROOT_DIR)}")

    if check_only:
        if out_of_sync:
            print("Out-of-sync math docs: " + ", ".join(out_of_sync), file=sys.stderr)
            return 1
        print("All math docs match Python sources.")
    return 0


def main():
    parser = argparse.ArgumentParser(description="Sync XWorlds mathematical specification markdown files.")
    parser.add_argument("--check", action="store_true", help="Exit non-zero if sibling markdown files are out of sync.")
    args = parser.parse_args()
    sys.exit(sync_all(check_only=args.check))


if __name__ == "__main__":
    main()
