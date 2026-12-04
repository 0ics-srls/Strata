#!/usr/bin/env python3
"""0ics: the gate of the release image of branch qwen4-v100-4090 (Dockerfile.ubuntu-ai, stage `prove`).

Upstream's own checks, the way upstream runs them:
- tools/check --only cmake-cpu: the engine's no-GPU tests (CMake preset cpu-check, ctest);
- pytest serve/ from terminal/ (tools/check py-serve) and terminal/tools/test_*.py + tools/test_*.py (py-tools).

Excluded, by full test id, each with its reason; anything else that fails stops the build. Writes a summary to the file
given as the only argument (the image keeps it as /opt/strata/PROVE.txt).
"""

import os
import subprocess
import sys
from pathlib import Path
from typing import Final

ROOT: Final = Path(__file__).resolve().parent.parent
TERMINAL: Final = ROOT / "terminal"
LIMIT_S: Final = 3600
# red on upstream main 781d7d55a as well, in setup code for Ling-3.2-Air (a family this branch does not run): the
# release commit 28c83e754 made Ling "released" and the setup tests still expect it hidden
LING: Final = "red on upstream 781d7d55a (Ling-3.2-Air setup, not run here)"
# the branch removes upstream's .github/workflows (they would spend our Actions minutes, as on v100-4090): these read them
WORKFLOWS: Final = "reads upstream's .github/workflows, removed on our branches"
EXCLUDED: Final = {
    "terminal/tools/test_setup_ling32.py::Offered::test_nothing_is_offered_without_a_source_or_a_file": LING,
    "terminal/tools/test_setup_ling32.py::Fetch::test_no_source_is_a_plain_failure_naming_the_variable": LING,
    "terminal/tools/test_setup_ling32.py::Fetch::test_a_missing_sidecar_that_cannot_be_fetched_is_a_warning_and_mtp_off": LING,
    "terminal/tools/test_setup_ling32.py::ConfigAndCatalog::test_the_catalog_lists_the_family_when_shown": LING,
    "terminal/tools/test_setup_feed_models.py::TerminalAndApp::test_without_a_list_the_table_is_the_same": LING,
    "terminal/tools/test_strata_mcp.py::MacCatalog::test_the_model_list_is_the_macs_sizes_with_unified_memory_verdicts": LING,
    "terminal/tools/test_no_llama_download.py::NoLlamaDownload::"
    "test_no_script_dockerfile_or_workflow_fetches_or_requires_a_llama_cpp_tree": WORKFLOWS,
    "tools/test_check_links.py::LinkCheck::test_current_pages_have_no_broken_local_links": WORKFLOWS,
}


def run(cmd: list[str], cwd: Path, label: str) -> str:
    # a login shell has USER: tools/test_strata_bench.py falls back to the name "tester" without it, and then asks the
    # redactor (which uses getpass.getuser(), "root" here) to hide a name that is not this machine's user
    env = {**os.environ, "USER": os.environ.get("USER") or __import__("getpass").getuser()}
    try:
        done = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=LIMIT_S, check=False)
    except subprocess.TimeoutExpired:
        raise SystemExit(f"FAIL {label}: over {LIMIT_S} s")
    if done.returncode != 0:
        sys.stderr.write((done.stdout + done.stderr)[-8000:])
        raise SystemExit(f"FAIL {label}")
    return next((r.strip() for r in reversed(done.stdout.splitlines()) if " passed" in r), "?")


def pytest(paths: list[str], cwd: Path, prefix: str, label: str) -> str:
    cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *paths]
    for test in EXCLUDED:
        if test.startswith(prefix):
            cmd += ["--deselect", test[len(prefix):]]
    return run(cmd, cwd, label)


def main() -> None:
    summary: Final = Path(sys.argv[1])
    lines = [f"ok   tools/check cmake-cpu: {run([sys.executable, 'tools/check', '--only', 'cmake-cpu', '--scratch', '/tmp/check'], ROOT, 'cmake-cpu')}"]
    lines.append(f"ok   pytest serve/: {pytest(['serve'], TERMINAL, 'terminal/', 'pytest serve/')}")
    # from terminal/, as tools/check py-tools runs them: the conversation-cache and MTP-fetch tests start their tools
    # relative to it. The node ids stay relative to the repository (pytest's rootdir), as EXCLUDED writes them.
    tools = sorted(str(p) for p in (TERMINAL / "tools").glob("test_*.py"))
    tools += sorted(str(p) for p in (ROOT / "tools").glob("test_*.py"))
    lines.append(f"ok   pytest terminal/tools/ tools/: {pytest(tools, TERMINAL, '', 'pytest tools')}")
    lines += [f"skip {t}: {why}" for t, why in EXCLUDED.items()]
    summary.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
