"""The small core in senpai/ stays under its line limit. See SPEC-CORE.md."""

from pathlib import Path

CORE = Path(__file__).parent.parent / "senpai"
LIMIT = 2000


def test_core_runtime_code_fits_the_line_limit():
    files = [*CORE.rglob("*.py"), *CORE.rglob("*.js")]
    lines = {
        str(path.relative_to(CORE)): len(path.read_text().splitlines())
        for path in files
        if path.name != "agent-lens.js"
    }
    assert sum(lines.values()) <= LIMIT, lines
