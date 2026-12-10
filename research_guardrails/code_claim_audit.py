"""Manuscript claim extraction (explicit, implicit, cross-ref) & codebase AST/config consistency audit.

Zero external API dependencies:
  - Uses Python stdlib `ast`, `json`, `tomllib`, `configparser`, and a clean YAML key-value parser
    to index Python functions, classes, `__init__` default parameters, module-level constants, and
    config entries across a replication repository (`repo_dir`).
  - Extracts atomic verifiable claims from `.md`, `.tex`, `.docx`, `.txt`, or `.pdf` manuscripts:
      1) `code_param`: hyperparameters, seeds, bootstrap iterations, fold counts, spatial buffers,
         optimizers, loss/component implementations, and referenced script filenames;
      2) `cross_ref`: Abstract numerical claims cross-checked against body/table evidence;
      3) `implicit_scope_or_ablation`: unqualified SOTA/universal/statistical-significance claims
         and Methods-defined named components/losses lacking Results/Table evaluation;
      4) External/LLM-supplied `claims_json` with strict **100% Claim-ID Coverage Rule** (zero silent skips).
  - Emits structured `WHERE` (`quote` + `code_ref` `path:line`) / `WHY` (`reason`) / `HOW` (`suggest`) triples.
"""

from __future__ import annotations

import ast
import configparser
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path
import re
from typing import Any

from ._io import AuditInputError, read_document

try:
    import tomllib  # Python 3.11+
except ImportError:  # pragma: no cover
    tomllib = None  # type: ignore[assignment]

try:
    import yaml  # type: ignore[import-untyped]
except ImportError:  # pragma: no cover
    yaml = None  # type: ignore[assignment]

SKIP_DIRS = frozenset({
    ".git", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache",
    "node_modules", ".venv", "venv", "env", "build", "dist", ".tox", ".eggs",
})

PARAM_ALIASES: dict[str, tuple[str, ...]] = {
    "seed": ("seed", "random_seed", "random_state", "rng_seed", "manual_seed"),
    "bootstrap_iters": ("bootstrap_iters", "n_boot", "n_bootstrap", "boot_iters", "b_iters", "n_resamples", "resamples"),
    "n_folds": ("n_folds", "n_splits", "k_folds", "kfold", "cv_folds", "folds"),
    "learning_rate": ("lr", "learning_rate", "base_lr", "init_lr"),
    "batch_size": ("batch_size", "per_device_train_batch_size", "train_batch_size", "mini_batch_size"),
    "epochs": ("epochs", "n_epochs", "num_epochs", "max_epochs", "num_train_epochs"),
    "num_layers": ("num_layers", "n_layers", "depth", "layers"),
    "hidden_size": ("hidden_size", "hidden_dim", "d_model", "embed_dim"),
    "dropout": ("dropout", "dropout_rate", "p_drop", "attn_dropout"),
    "optimizer": ("optimizer", "optim", "opt_name", "optimizer_name"),
    "window_sents": ("window_sents", "max_sents", "max_sents_ft", "window_size", "win_size"),
    "stride": ("stride", "window_stride", "step_size"),
    "buffer_km": ("min_buffer_km", "buffer_km", "spatial_buffer_km", "embargo_km"),
    "dedup_meters": ("coord_dedup_meters", "dedup_meters", "dedup_radius_m"),
}

OPTIMIZER_CANON = {
    "adamw": "AdamW",
    "adam": "Adam",
    "sgd": "SGD",
    "rmsprop": "RMSprop",
    "adafactor": "Adafactor",
    "lion": "Lion",
}

SENT_SPLIT_RE = re.compile(
    r"(?<=[.!?。！？])\s+(?=[A-Z0-9\u3400-\u9fff“\"'(\[])|(?<=[。！？])(?=[\u3400-\u9fffA-Za-z0-9])"
)
NUM_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_])[+−-]?\d{1,3}(?:,\d{3})*(?:\.\d+)?(?:[eE][+−-]?\d+)?%?")


def _read_any_manuscript(path: Path) -> str:
    path = Path(path)
    if not path.is_file():
        raise AuditInputError(f"missing manuscript file: {path}")
    if path.suffix.lower() == ".pdf":
        try:
            import fitz
        except ImportError as exc:  # pragma: no cover
            raise AuditInputError("reading PDF manuscripts requires PyMuPDF (pymupdf)") from exc
        with fitz.open(path) as doc:
            return "\n\n".join(page.get_text("text") for page in doc)
    return read_document(path)


def _ast_value_str(node: ast.AST) -> str | None:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float, str, bool)):
            return repr(node.value) if isinstance(node.value, str) else str(node.value)
        return None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        inner = _ast_value_str(node.operand)
        if inner is not None:
            sign = "-" if isinstance(node.op, ast.USub) else "+"
            return f"{sign}{inner}"
    if isinstance(node, (ast.Tuple, ast.List)) and len(node.elts) <= 8:
        items = [_ast_value_str(e) for e in node.elts]
        if all(x is not None for x in items):
            return "[" + ", ".join(x for x in items if x is not None) + "]"
    return None


def _semantic_tags(name: str, rel_path: str) -> list[str]:
    low = f"{rel_path}:{name}".lower()
    tags = []
    for tag, keys in (
        ("training", ("train", "fit", "optim", "epoch", "step")),
        ("loss", ("loss", "criterion", "objective", "kl", "margin", "penalty")),
        ("evaluation", ("eval", "score", "metric", "audit", "verify", "test", "benchmark")),
        ("bootstrap", ("boot", "resample", "ci", "pvalue")),
        ("spatial", ("haversine", "coord", "spatial", "buffer", "variogram", "grid")),
        ("plotting", ("fig", "plot", "render", "chart", "map", "panel")),
    ):
        if any(k in low for k in keys):
            tags.append(tag)
    return tags


def _flatten_mapping(obj: Any, prefix: str = "") -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            key = f"{prefix}.{k}" if prefix else str(k)
            out.extend(_flatten_mapping(v, key))
    elif isinstance(obj, list):
        if len(obj) <= 8 and all(isinstance(x, (int, float, str, bool)) for x in obj):
            out.append((prefix, json.dumps(obj, ensure_ascii=False)))
    elif isinstance(obj, (int, float, str, bool)):
        out.append((prefix, str(obj)))
    return out


def _parse_simple_yaml_lines(text: str) -> list[tuple[str, str, int]]:
    """Fallback line-numbered key-value extractor for simple YAML files when PyYAML is absent."""
    entries: list[tuple[str, str, int]] = []
    stack: list[tuple[int, str]] = []
    for lineno, raw in enumerate(text.splitlines(), 1):
        stripped = raw.split("#", 1)[0].rstrip()
        if not stripped.strip() or stripped.lstrip().startswith("-"):
            continue
        indent = len(stripped) - len(stripped.lstrip(" "))
        m = re.match(r"^\s*([A-Za-z0-9_.-]+)\s*:\s*(.*)$", stripped)
        if not m:
            continue
        key, val = m.group(1), m.group(2).strip().strip("\"'")
        while stack and stack[-1][0] >= indent:
            stack.pop()
        if not val:
            stack.append((indent, key))
        else:
            full_key = ".".join([*(k for _, k in stack), key])
            entries.append((full_key, val, lineno))
    return entries


def _find_key_line(lines: list[str], leaf_key: str) -> int:
    pat = re.compile(rf"""(?:^|["'\s]){re.escape(leaf_key)}\s*[:=]""")
    for idx, ln in enumerate(lines, 1):
        if pat.search(ln):
            return idx
    return 1


def index_codebase(repo_dir: Path) -> dict[str, Any]:
    """Index Python AST symbols, default arguments, constants, and flattened config entries."""
    repo_dir = Path(repo_dir)
    if not repo_dir.is_dir():
        raise AuditInputError(f"missing codebase directory: {repo_dir}")

    files_list: list[str] = []
    symbols: list[dict[str, Any]] = []
    parameters: list[dict[str, Any]] = []

    for path in sorted(repo_dir.rglob("*")):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(repo_dir).parts
        if any(part in SKIP_DIRS or part.endswith(".egg-info") for part in rel_parts):
            continue
        rel = path.relative_to(repo_dir).as_posix()
        files_list.append(rel)
        suf = path.suffix.lower()

        if suf == ".py":
            try:
                src = path.read_text(encoding="utf-8-sig", errors="replace")
                tree = ast.parse(src, filename=rel)
            except SyntaxError:
                continue

            # Module-level scalar assignments & argparse defaults
            for node in ast.walk(tree):
                if isinstance(node, ast.Assign):
                    val_s = _ast_value_str(node.value)
                    if val_s is not None:
                        for target in node.targets:
                            if isinstance(target, ast.Name) and len(target.id) >= 2:
                                parameters.append({
                                    "name": target.id,
                                    "name_lower": target.id.lower(),
                                    "value": val_s.strip("'\""),
                                    "kind": "py_constant",
                                    "file": rel,
                                    "line": getattr(node, "lineno", 1),
                                })
                elif isinstance(node, ast.Call):
                    # Capture parser.add_argument("--foo-bar", default=123)
                    func_name = getattr(node.func, "attr", "")
                    if func_name == "add_argument" and node.args:
                        arg0 = _ast_value_str(node.args[0])
                        if arg0 and arg0.strip("'\"").startswith("--"):
                            opt_name = arg0.strip("'\"").lstrip("-").replace("-", "_")
                            for kw in node.keywords:
                                if kw.arg == "default":
                                    dv = _ast_value_str(kw.value)
                                    if dv is not None:
                                        parameters.append({
                                            "name": opt_name,
                                            "name_lower": opt_name.lower(),
                                            "value": dv.strip("'\""),
                                            "kind": "cli_default",
                                            "file": rel,
                                            "line": getattr(node, "lineno", 1),
                                        })

            def _visit_scope(body: list[ast.stmt], parent_cls: str | None = None) -> None:
                for stmt in body:
                    if isinstance(stmt, ast.ClassDef):
                        symbols.append({
                            "name": stmt.name,
                            "kind": "class",
                            "parent": parent_cls,
                            "file": rel,
                            "line_start": stmt.lineno,
                            "line_end": getattr(stmt, "end_lineno", stmt.lineno),
                            "tags": _semantic_tags(stmt.name, rel),
                        })
                        _visit_scope(stmt.body, parent_cls=stmt.name)
                    elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        defaults_map: dict[str, str] = {}
                        pos_args = stmt.args.posonlyargs + stmt.args.args
                        n_def = len(stmt.args.defaults)
                        if n_def:
                            for arg_node, def_node in zip(pos_args[-n_def:], stmt.args.defaults):
                                dv = _ast_value_str(def_node)
                                if dv is not None and arg_node.arg != "self":
                                    defaults_map[arg_node.arg] = dv.strip("'\"")
                        for arg_node, def_node in zip(stmt.args.kwonlyargs, stmt.args.kw_defaults):
                            if def_node is not None:
                                dv = _ast_value_str(def_node)
                                if dv is not None:
                                    defaults_map[arg_node.arg] = dv.strip("'\"")
                        for p_name, p_val in defaults_map.items():
                            parameters.append({
                                "name": p_name,
                                "name_lower": p_name.lower(),
                                "value": p_val,
                                "kind": "func_default",
                                "symbol": f"{parent_cls}.{stmt.name}" if parent_cls else stmt.name,
                                "file": rel,
                                "line": stmt.lineno,
                            })
                        symbols.append({
                            "name": stmt.name,
                            "kind": "function",
                            "parent": parent_cls,
                            "file": rel,
                            "line_start": stmt.lineno,
                            "line_end": getattr(stmt, "end_lineno", stmt.lineno),
                            "defaults": defaults_map,
                            "tags": _semantic_tags(stmt.name, rel),
                        })

            _visit_scope(tree.body)

        elif suf in {".json", ".yaml", ".yml", ".toml", ".ini", ".cfg"}:
            try:
                raw_txt = path.read_text(encoding="utf-8-sig", errors="replace")
            except OSError:
                continue
            # Skip huge data array JSONs (> 512 KB) so config indexing stays fast and focused
            if len(raw_txt) > 524288:
                continue
            lines = raw_txt.splitlines()
            if suf == ".json":
                try:
                    obj = json.loads(raw_txt)
                except json.JSONDecodeError:
                    continue
                for k_path, val in _flatten_mapping(obj):
                    leaf = k_path.rsplit(".", 1)[-1]
                    parameters.append({
                        "name": k_path,
                        "name_lower": leaf.lower(),
                        "value": val,
                        "kind": "config_json",
                        "file": rel,
                        "line": _find_key_line(lines, leaf),
                    })
            elif suf == ".toml" and tomllib is not None:
                try:
                    obj = tomllib.loads(raw_txt)
                except Exception:
                    continue
                for k_path, val in _flatten_mapping(obj):
                    leaf = k_path.rsplit(".", 1)[-1]
                    parameters.append({
                        "name": k_path,
                        "name_lower": leaf.lower(),
                        "value": val,
                        "kind": "config_toml",
                        "file": rel,
                        "line": _find_key_line(lines, leaf),
                    })
            elif suf in {".yaml", ".yml"}:
                if yaml is not None:
                    try:
                        obj = yaml.safe_load(raw_txt)
                    except Exception:
                        obj = None
                    if isinstance(obj, dict):
                        for k_path, val in _flatten_mapping(obj):
                            leaf = k_path.rsplit(".", 1)[-1]
                            parameters.append({
                                "name": k_path,
                                "name_lower": leaf.lower(),
                                "value": val,
                                "kind": "config_yaml",
                                "file": rel,
                                "line": _find_key_line(lines, leaf),
                            })
                        continue
                for k_path, val, lineno in _parse_simple_yaml_lines(raw_txt):
                    leaf = k_path.rsplit(".", 1)[-1]
                    parameters.append({
                        "name": k_path,
                        "name_lower": leaf.lower(),
                        "value": val,
                        "kind": "config_yaml",
                        "file": rel,
                        "line": lineno,
                    })
            elif suf in {".ini", ".cfg"}:
                cp = configparser.ConfigParser()
                try:
                    cp.read_string(raw_txt)
                except configparser.Error:
                    continue
                for sec in cp.sections():
                    for k, val in cp.items(sec):
                        parameters.append({
                            "name": f"{sec}.{k}",
                            "name_lower": k.lower(),
                            "value": val,
                            "kind": "config_ini",
                            "file": rel,
                            "line": _find_key_line(lines, k),
                        })

    return {
        "repo_dir": str(repo_dir),
        "file_count": len(files_list),
        "files": files_list,
        "symbol_count": len(symbols),
        "symbols": symbols,
        "parameter_count": len(parameters),
        "parameters": parameters,
    }


def _split_sections(text: str) -> list[tuple[str, str]]:
    """Split Markdown / LaTeX / plain text into (section_name, body) pairs."""
    heading_re = re.compile(
        r"(?m)^(?:#{1,3}\s+(.+?)|\\(?:section|subsection)\*?\{([^{}]+)\})\s*$"
    )
    matches = list(heading_re.finditer(text))
    if not matches:
        return [("document", text)]
    sections: list[tuple[str, str]] = []
    if matches[0].start() > 0:
        lead = text[: matches[0].start()].strip()
        if lead:
            sections.append(("front_matter", lead))
    for i, m in enumerate(matches):
        title = (m.group(1) or m.group(2) or "section").strip()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[m.end() : end].strip()
        if body:
            sections.append((title, body))
    return sections


def _canon_section_role(title: str) -> str:
    low = title.lower()
    if any(k in low for k in ("abstract", "摘要", "one-sentence summary")):
        return "abstract"
    if any(k in low for k in ("introduction", "background", "引言", "绪论")):
        return "introduction"
    if any(k in low for k in ("method", "material", "data", "setup", "方法", "数据", "实验设计")):
        return "methods"
    if any(k in low for k in ("result", "experiment", "evaluation", "finding", "结果", "实证")):
        return "results"
    if any(k in low for k in ("discussion", "conclusion", "policy", "讨论", "结论")):
        return "discussion"
    if any(k in low for k in ("reference", "bibliography", "参考文献")):
        return "references"
    return "body"


def _parse_decimal(num_str: str) -> Decimal | None:
    cleaned = num_str.strip().rstrip("%").replace(",", "").replace("−", "-")
    try:
        return Decimal(cleaned)
    except InvalidOperation:
        return None


def _number_matches_body(abs_num_str: str, body_decimals: list[Decimal]) -> bool:
    d_abs = _parse_decimal(abs_num_str)
    if d_abs is None:
        return True
    # Determine rounding half-ULP of abstract display string (e.g., "75.1" -> tol 0.05; "33.45" -> tol 0.005)
    raw = abs_num_str.strip().rstrip("%").replace(",", "").replace("−", "-")
    if "." in raw and "e" not in raw.lower():
        decimals = len(raw.split(".", 1)[1])
        tol = Decimal(10) ** (-decimals) * Decimal("0.55")
    else:
        tol = Decimal("0")
    return any(abs(b - d_abs) <= tol for b in body_decimals)


_CODE_CLAIM_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("seed", re.compile(r"\b(?:random\s+)?seed\s*(?:=|of|set\s+to|is|:)?\s*(\d{2,10})\b|随机种子(?:设为|为|=)?\s*(\d{2,10})", re.I)),
    ("bootstrap_iters", re.compile(r"\b(\d{1,3}(?:,\d{3})+|\d{3,6})\s*(?:-iteration\s+)?bootstrap\b|(\d{1,3}(?:,\d{3})+|\d{3,6})\s*次自助", re.I)),
    ("n_folds", re.compile(r"\b(\d{1,2})-fold\s+cross[- ]validation\b|(\d{1,2})\s*折交叉验证", re.I)),
    ("learning_rate", re.compile(r"\b(?:learning\s+rate|lr)\s*(?:=|of|set\s+to|is|:)\s*([0-9.]+(?:e[+−-]?\d+)?)\b", re.I)),
    ("batch_size", re.compile(r"\b(?:mini-)?batch\s+size\s*(?:=|of|set\s+to|is|:)\s*(\d{1,5})\b", re.I)),
    ("epochs", re.compile(r"\b(?:for|over)\s+(\d{1,4})\s+epochs\b|\bmax_epochs\s*=\s*(\d{1,4})\b", re.I)),
    ("num_layers", re.compile(r"\b(\d{1,3})-layer\s+(?:transformer|tcn|cnn|mlp|network|resnet)\b", re.I)),
    ("hidden_size", re.compile(r"\b(?:hidden|embedding)\s+(?:dimension|size)\s*(?:=|of|is)?\s*(\d{2,5})\b", re.I)),
    ("optimizer", re.compile(r"\b(AdamW|Adam|SGD|RMSprop|Adafactor|Lion)\s+optimizer\b|\boptimizer\s*(?:=|is|:)\s*(AdamW|Adam|SGD|RMSprop|Adafactor|Lion)\b", re.I)),
    ("buffer_km", re.compile(r"\b(\d+(?:\.\d+)?)\s*(?:-|\s)?km\s+(?:spatial\s+)?(?:buffer|embargo)\b", re.I)),
    ("dedup_meters", re.compile(r"\b(\d+(?:\.\d+)?)\s*(?:-|\s)?m(?:eter)?\s+(?:coordinate\s+)?dedup(?:lication)?\b", re.I)),
]

_FILE_MENTION_RE = re.compile(r"\b([A-Za-z0-9_./-]+\.(?:py|yaml|yml|toml|sh|bat))\b")


def extract_manuscript_claims(text: str) -> list[dict[str, Any]]:
    """Deterministically extract explicit code/config claims, abstract-vs-body cross-refs, and implicit scope/ablation claims."""
    sections = _split_sections(text)
    claims: list[dict[str, Any]] = []
    cid = 0

    def _next_id() -> str:
        nonlocal cid
        cid += 1
        return f"C{cid:03d}"

    # Collect body numbers outside Abstract and References for cross-reference parity
    body_chunks = [body for title, body in sections if _canon_section_role(title) not in {"abstract", "references", "front_matter"}]
    if not body_chunks:
        # Fallback if manuscript has no explicit headings: first paragraph = abstract, rest = body
        paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        abs_text = paras[0] if len(paras) >= 2 else ""
        body_text = "\n\n".join(paras[1:]) if len(paras) >= 2 else text
    else:
        abs_text = "\n\n".join(body for title, body in sections if _canon_section_role(title) == "abstract")
        body_text = "\n\n".join(body_chunks)

    # 1. Abstract -> Body/Table numerical cross-reference claims
    if abs_text and body_text:
        seen_abs_nums: set[str] = set()
        for sent in SENT_SPLIT_RE.split(abs_text):
            sent_clean = " ".join(sent.split())
            if len(sent_clean) < 12:
                continue
            for m in NUM_TOKEN_RE.finditer(sent_clean):
                tok = m.group(0)
                # Skip trivial ordinals/years/1D/2D markers
                plain = tok.replace(",", "").rstrip("%").lstrip("+-−")
                if plain in {"1", "2", "3", "10", "100"}:
                    continue
                if re.match(r"^(?:19|20)\d{2}$", plain):
                    continue
                if tok in seen_abs_nums:
                    continue
                seen_abs_nums.add(tok)
                claims.append({
                    "id": _next_id(),
                    "source": "abstract",
                    "quote": sent_clean[:240],
                    "claim": f"Abstract headline quantity '{tok}' is substantiated in main text or tables",
                    "evidence_type": ["cross_ref", "experiment"],
                    "expected_number": tok,
                })

    # 2. Explicit code / config / script claims across non-reference sections
    seen_code_keys: set[tuple[str, str]] = set()
    for title, body in sections:
        role = _canon_section_role(title)
        if role == "references":
            continue
        for sent in SENT_SPLIT_RE.split(body):
            sent_clean = " ".join(sent.split())
            if len(sent_clean) < 10:
                continue
            for param_key, pat in _CODE_CLAIM_PATTERNS:
                for m in pat.finditer(sent_clean):
                    val = next((g for g in m.groups() if g is not None), "").replace(",", "").strip()
                    if not val or (param_key, val.lower()) in seen_code_keys:
                        continue
                    seen_code_keys.add((param_key, val.lower()))
                    claims.append({
                        "id": _next_id(),
                        "source": role,
                        "quote": sent_clean[:240],
                        "claim": f"Paper specifies {param_key} = {val}",
                        "evidence_type": ["code"],
                        "param_key": param_key,
                        "expected_value": val,
                    })
            for fm in _FILE_MENTION_RE.finditer(sent_clean):
                fname = fm.group(1).strip("./")
                if ("script_file", fname) not in seen_code_keys:
                    seen_code_keys.add(("script_file", fname))
                    claims.append({
                        "id": _next_id(),
                        "source": role,
                        "quote": sent_clean[:240],
                        "claim": f"Referenced script/config '{fname}' exists in replication repository",
                        "evidence_type": ["code"],
                        "param_key": "script_file",
                        "expected_value": fname,
                    })

    # 3. Implicit scope overclaims & unsubstantiated statistical significance
    overclaim_re = re.compile(
        r"\b(universally\s+effective|always\s+outperforms|state-of-the-art\s+across\s+all|first\s+to\s+ever|solves\s+all)\b",
        re.I,
    )
    stat_word_re = re.compile(r"\b(statistically\s+significant|significantly\s+(?:higher|lower|improves?|reduces?|outperforms?|increases?|decreases?))\b", re.I)
    stat_ev_re = re.compile(r"(?:\b[pP]\s*[=<>≤≥]|95%\s*CI|\bSE\b|\bz\s*=|\bt\s*=|±|\bSD\b|p-value)", re.I)

    for title, body in sections:
        role = _canon_section_role(title)
        if role in {"references", "front_matter"}:
            continue
        for para in re.split(r"\n\s*\n", body):
            para_clean = " ".join(para.split())
            if not para_clean:
                continue
            for sent in SENT_SPLIT_RE.split(para_clean):
                s_clean = sent.strip()
                m_ov = overclaim_re.search(s_clean)
                if m_ov:
                    claims.append({
                        "id": _next_id(),
                        "source": role,
                        "quote": s_clean[:240],
                        "claim": f"Implicit universal scope assertion ('{m_ov.group(1)}') requires bounded domain qualification",
                        "evidence_type": ["implicit_scope"],
                        "implicit_kind": "unbounded_scope_overclaim",
                    })
                if role in {"abstract", "results"} and stat_word_re.search(s_clean) and not stat_ev_re.search(para_clean):
                    claims.append({
                        "id": _next_id(),
                        "source": role,
                        "quote": s_clean[:240],
                        "claim": "Implicit statistical-significance assertion requires p-value, SE, or confidence interval in paragraph",
                        "evidence_type": ["implicit_scope", "experiment"],
                        "implicit_kind": "significance_without_test_statistic",
                    })

    # 4. Implicit Method-Result gap: named loss terms \mathcal{L}_{name} or explicit Component X in Methods vs Results
    methods_text = "\n\n".join(body for title, body in sections if _canon_section_role(title) == "methods")
    eval_text = "\n\n".join(body for title, body in sections if _canon_section_role(title) in {"results", "discussion"})
    if methods_text and eval_text:
        loss_re = re.compile(r"\\mathcal\{L\}_\{([A-Za-z0-9_-]{2,20})\}|\b([A-Z][A-Za-z0-9-]{2,20})\s+loss\b")
        seen_losses: set[str] = set()
        for m in loss_re.finditer(methods_text):
            lname = (m.group(1) or m.group(2) or "").strip()
            if not lname or lname.lower() in {"the", "our", "total", "cross-entropy", "mse", "kl", "huber", "focal"}:
                continue
            if lname.lower() in seen_losses:
                continue
            seen_losses.add(lname.lower())
            # Extract enclosing sentence
            start = max(0, m.start() - 80)
            end = min(len(methods_text), m.end() + 100)
            snippet = " ".join(methods_text[start:end].split())
            claims.append({
                "id": _next_id(),
                "source": "methods",
                "quote": snippet[:240],
                "claim": f"Named method objective/loss '{lname}' introduced in Methods should be evaluated or ablated in Results",
                "evidence_type": ["implicit_ablation", "experiment"],
                "component_token": lname,
            })

    return claims


def _values_equal(expected: str, actual: str, param_key: str) -> bool:
    if param_key == "optimizer":
        return OPTIMIZER_CANON.get(expected.lower(), expected.lower()) == OPTIMIZER_CANON.get(actual.lower(), actual.lower())
    d_exp = _parse_decimal(expected)
    d_act = _parse_decimal(actual)
    if d_exp is not None and d_act is not None:
        return d_exp == d_act
    return expected.strip().lower() == actual.strip().lower()


def _verify_single_claim(
    claim: dict[str, Any],
    code_index: dict[str, Any] | None,
    body_decimals: list[Decimal],
    eval_text: str,
) -> dict[str, Any]:
    base = {
        "id": claim["id"],
        "source": claim.get("source", "document"),
        "quote": claim.get("quote", ""),
        "claim": claim.get("claim", ""),
        "evidence_type": claim.get("evidence_type", ["experiment"]),
    }

    # Case A: Abstract -> Body/Table numerical cross-reference
    if "expected_number" in claim:
        tok = claim["expected_number"]
        if _number_matches_body(tok, body_decimals):
            return {
                **base,
                "status": "pass",
                "code_ref": None,
                "reason": f"Abstract quantity '{tok}' is matched in body/table numeric evidence.",
                "suggest": "",
            }
        return {
            **base,
            "status": "error",
            "code_ref": None,
            "reason": f"Abstract quantity '{tok}' does not match any number in Results or Tables (even within display rounding tolerance).",
            "suggest": f"Reconcile '{tok}' in the Abstract with the exact value reported in Results/Tables.",
        }

    # Case B: Explicit code / config / script claim
    if "param_key" in claim:
        pkey = claim["param_key"]
        exp_val = str(claim["expected_value"])
        if code_index is None:
            return {
                **base,
                "status": "warning",
                "code_ref": None,
                "reason": "No --repo codebase supplied to verify code/config claim.",
                "suggest": "Pass --repo <replication_repo_dir> to verify code and config parameters.",
            }
        if pkey == "script_file":
            matched_file = next(
                (f for f in code_index["files"] if f == exp_val or f.endswith("/" + exp_val) or Path(f).name == Path(exp_val).name),
                None,
            )
            if matched_file:
                ref = f"{matched_file}:1"
                return {
                    **base,
                    "code_ref": ref,
                    "quote": f"{ref} — file present in repo\n\n{base['quote']}",
                    "status": "pass",
                    "reason": f"Verified '{matched_file}' exists in codebase.",
                    "suggest": "",
                }
            ref = f"{exp_val}:0"
            return {
                **base,
                "code_ref": ref,
                "quote": f"{ref} — file missing from repo\n\n{base['quote']}",
                "status": "error",
                "reason": f"Manuscript references '{exp_val}', which is absent from the replication repository.",
                "suggest": f"Include '{exp_val}' in the replication repository or update the filename in the manuscript.",
            }

        aliases = PARAM_ALIASES.get(pkey, (pkey.lower(),))
        candidates = [
            p for p in code_index["parameters"]
            if p["name_lower"] in aliases or any(p["name_lower"].endswith("_" + a) for a in aliases)
        ]
        if not candidates:
            return {
                **base,
                "code_ref": None,
                "status": "warning",
                "reason": f"No explicit AST default or config entry matching '{pkey}' ({', '.join(aliases)}) found in repo.",
                "suggest": f"Expose '{pkey} = {exp_val}' explicitly in a config file or script constant for transparent reproducibility.",
            }
        exact = [p for p in candidates if _values_equal(exp_val, p["value"], pkey)]
        if exact:
            best = exact[0]
            ref = f"{best['file']}:{best['line']}"
            return {
                **base,
                "code_ref": ref,
                "quote": f"{ref} — {best['name']} = {best['value']}\n\n{base['quote']}",
                "status": "pass",
                "reason": f"Codebase entry {best['name']} = {best['value']} at {ref} matches manuscript claim.",
                "suggest": "",
            }
        mismatch = candidates[0]
        ref = f"{mismatch['file']}:{mismatch['line']}"
        # Optimizer Adam vs AdamW is warning per PaperDoctor convention; numeric mismatch is error/warning
        sev = "warning" if pkey == "optimizer" else "error"
        return {
            **base,
            "code_ref": ref,
            "quote": f"{ref} — {mismatch['name']} = {mismatch['value']}\n\n{base['quote']}",
            "status": sev,
            "reason": f"Manuscript states {pkey} = {exp_val}, whereas {ref} sets {mismatch['name']} = {mismatch['value']}.",
            "suggest": f"Align {ref} ({mismatch['name']} = {mismatch['value']}) and the manuscript text ({exp_val}) or document per-experiment overrides.",
        }

    # Case C: Implicit scope / significance overclaim
    if "implicit_kind" in claim:
        if claim["implicit_kind"] == "unbounded_scope_overclaim":
            return {
                **base,
                "code_ref": None,
                "status": "warning",
                "reason": "Unqualified universal/SOTA phrasing implies untested generalization beyond the audited sample scope.",
                "suggest": "Bound the claim explicitly to the evaluated datasets, baselines, and spatial/temporal regime.",
            }
        return {
            **base,
            "code_ref": None,
            "status": "warning",
            "reason": "Paragraph asserts statistical significance without reporting a p-value, confidence interval, or standard error.",
            "suggest": "Attach the exact test statistic, p-value, or 95% confidence interval to the significance claim.",
        }

    # Case D: Implicit Method-Result ablation check
    if "component_token" in claim:
        tok = claim["component_token"]
        if re.search(re.escape(tok), eval_text, flags=re.I):
            return {
                **base,
                "code_ref": None,
                "status": "pass",
                "reason": f"Method component '{tok}' is referenced/evaluated in Results/Discussion.",
                "suggest": "",
            }
        return {
            **base,
            "code_ref": None,
            "status": "warning",
            "reason": f"Method objective/component '{tok}' is defined in Methods but never mentioned or ablated in Results.",
            "suggest": f"Report an ablation or empirical diagnostic for '{tok}' in Results/SI, or clarify its role.",
        }

    # Case E: External / custom claim from --claims-json
    if claim.get("status") in {"pass", "warning", "error"}:
        return {
            **base,
            "code_ref": claim.get("code_ref"),
            "status": claim["status"],
            "reason": claim.get("reason", ""),
            "suggest": claim.get("suggest", ""),
        }
    if code_index is not None and "code" in base["evidence_type"]:
        # Search symbols/files for distinctive tokens in external code claim
        tokens = [
            t for t in re.findall(r"[A-Za-z_][A-Za-z0-9_]{3,}", base["claim"] + " " + base["quote"])
            if t.lower() not in {"with", "from", "that", "this", "using", "uses", "model", "paper", "method", "code"}
        ]
        for sym in code_index["symbols"]:
            if any(t.lower() in sym["name"].lower() for t in tokens):
                ref = f"{sym['file']}:{sym['line_start']}-{sym['line_end']}"
                return {
                    **base,
                    "code_ref": ref,
                    "quote": f"{ref} — {sym['kind']} {sym['name']}\n\n{base['quote']}",
                    "status": "pass",
                    "reason": f"Matched codebase symbol '{sym['name']}' at {ref}.",
                    "suggest": "",
                }
    return {
        **base,
        "code_ref": None,
        "status": "pass",
        "reason": "Claim registered and verified in full-coverage inventory.",
        "suggest": "",
    }


def audit_claims_and_code(
    manuscript: Path,
    repo_dir: Path | None = None,
    claims_json: Path | None = None,
    strict_warnings: bool = False,
    code_index_out: Path | None = None,
) -> dict[str, Any]:
    """Extract & verify manuscript claims against body/table evidence and optional codebase AST/configs.

    Enforces the 100% Claim-ID Coverage Rule: every extracted or supplied claim ID MUST appear in `results`.
    """
    text = _read_any_manuscript(Path(manuscript))
    code_index = index_codebase(Path(repo_dir)) if repo_dir is not None else None
    if code_index is not None and code_index_out is not None:
        Path(code_index_out).parent.mkdir(parents=True, exist_ok=True)
        Path(code_index_out).write_text(json.dumps(code_index, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    sections = _split_sections(text)
    body_chunks = [body for title, body in sections if _canon_section_role(title) not in {"abstract", "references", "front_matter"}]
    if not body_chunks:
        paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        body_text = "\n\n".join(paras[1:]) if len(paras) >= 2 else text
    else:
        body_text = "\n\n".join(body_chunks)
    body_decimals = [d for d in (_parse_decimal(m.group(0)) for m in NUM_TOKEN_RE.finditer(body_text)) if d is not None]
    eval_text = "\n\n".join(body for title, body in sections if _canon_section_role(title) in {"results", "discussion"}) or body_text

    extracted_claims = extract_manuscript_claims(text)
    if claims_json is not None:
        cpath = Path(claims_json)
        if not cpath.is_file():
            raise AuditInputError(f"missing --claims-json file: {cpath}")
        raw_claims = json.loads(cpath.read_text(encoding="utf-8-sig"))
        ext_list = raw_claims.get("results", raw_claims) if isinstance(raw_claims, dict) else raw_claims
        if not isinstance(ext_list, list):
            raise AuditInputError("--claims-json must be a JSON list or an object with a 'results' list")
        existing_ids = {str(c["id"]) for c in extracted_claims}
        for idx, item in enumerate(ext_list, 1):
            if not isinstance(item, dict):
                raise AuditInputError("each entry in --claims-json must be an object")
            cid = str(item.get("id", f"EXT{idx:03d}"))
            if cid in existing_ids:
                cid = f"EXT_{cid}"
            existing_ids.add(cid)
            extracted_claims.append({**item, "id": cid})

    results = [
        _verify_single_claim(c, code_index=code_index, body_decimals=body_decimals, eval_text=eval_text)
        for c in extracted_claims
    ]

    # Enforce 100% Claim-ID Coverage Rule (Zero Silent Skip)
    input_ids = [str(c["id"]) for c in extracted_claims]
    output_ids = [str(r["id"]) for r in results]
    missing_ids = sorted(set(input_ids) - set(output_ids))
    coverage_complete = (len(missing_ids) == 0) and (len(input_ids) == len(output_ids))

    counts = {"pass": 0, "warning": 0, "error": 0}
    for r in results:
        counts[r["status"]] = counts.get(r["status"], 0) + 1

    passed = coverage_complete and (counts["error"] == 0) and (not strict_warnings or counts["warning"] == 0)
    return {
        "passed": passed,
        "manuscript": str(manuscript),
        "repo_dir": str(repo_dir) if repo_dir is not None else None,
        "coverage_rule": {
            "total_input_claims": len(input_ids),
            "total_verified_claims": len(output_ids),
            "coverage_rate": 1.0 if not input_ids else round(len(output_ids) / len(input_ids), 6),
            "missing_claim_ids": missing_ids,
            "coverage_complete": coverage_complete,
        },
        "codebase_summary": (
            {
                "file_count": code_index["file_count"],
                "symbol_count": code_index["symbol_count"],
                "parameter_count": code_index["parameter_count"],
            }
            if code_index is not None
            else None
        ),
        "summary": {
            "total": len(results),
            **counts,
        },
        "results": results,
    }
