"""Tests for dependency update scripts and check_updates integration."""
from __future__ import annotations

import logging
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = ROOT / "scripts"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import check_updates  # noqa: E402


def _strip_ps_strings_and_comments(text: str) -> str:
    """Strip PowerShell comments and string literals for operator/brace checks."""
    out: list[str] = []
    i = 0
    n = len(text)
    in_block_comment = False
    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if in_block_comment:
            if ch == "#" and nxt == ">":
                in_block_comment = False
                i += 2
            else:
                if ch == "\n":
                    out.append("\n")
                i += 1
            continue
        if ch == "<" and nxt == "#":
            in_block_comment = True
            i += 2
            continue
        if ch == "#":
            while i < n and text[i] != "\n":
                i += 1
            continue
        if ch == '"':
            i += 1
            while i < n:
                if text[i] == "`" and i + 1 < n:
                    i += 2
                    continue
                if text[i] == '"':
                    i += 1
                    break
                i += 1
            out.append('""')
            continue
        if ch == "'":
            i += 1
            while i < n:
                if text[i] == "'" and i + 1 < n and text[i + 1] == "'":
                    i += 2
                    continue
                if text[i] == "'":
                    i += 1
                    break
                i += 1
            out.append("''")
            continue
        out.append(ch)
        i += 1
    return "".join(out)


class CheckUpdatesTests(unittest.TestCase):
    def test_windows_uses_update_deps_ps1_when_powershell_available(self) -> None:
        fake_cp = subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr="")
        with mock.patch.object(check_updates.sys, "platform", "win32"), \
             mock.patch.object(check_updates.shutil, "which", side_effect=lambda name: "C:\\pwsh.exe" if name == "pwsh" else None), \
             mock.patch.object(check_updates.subprocess, "run", return_value=fake_cp) as run_mock:
            check_updates.run_dependency_check(timeout_s=30.0)

        cmd = run_mock.call_args.args[0]
        self.assertEqual(cmd[0], "C:\\pwsh.exe")
        self.assertIn("-File", cmd)
        self.assertIn(str(check_updates.UPDATE_SCRIPT_PS1), cmd)
        self.assertEqual(cmd[-1], "-Check")

    def test_windows_falls_back_to_conflict_checker_without_powershell(self) -> None:
        fake_cp = subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr="")
        with mock.patch.object(check_updates.sys, "platform", "win32"), \
             mock.patch.object(check_updates.shutil, "which", return_value=None), \
             mock.patch.object(check_updates.subprocess, "run", return_value=fake_cp) as run_mock:
            check_updates.run_dependency_check(timeout_s=30.0)

        cmd = run_mock.call_args.args[0]
        self.assertEqual(cmd[1], str(check_updates.CONFLICT_CHECKER))

    def test_unix_uses_update_deps_sh_check(self) -> None:
        fake_cp = subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr="")
        with mock.patch.object(check_updates.sys, "platform", "linux"), \
             mock.patch.object(check_updates.subprocess, "run", return_value=fake_cp) as run_mock:
            check_updates.run_dependency_check(timeout_s=30.0)

        cmd = run_mock.call_args.args[0]
        self.assertEqual(cmd[:3], ["bash", str(check_updates.UPDATE_SCRIPT), "--check"])

    def test_run_check_body_drift_message_matches_platform(self) -> None:
        fake_cp = subprocess.CompletedProcess(args=[], returncode=2, stdout="drift", stderr="")
        with tempfile.TemporaryDirectory() as tmp:
            marker = Path(tmp) / "marker"
            for plat, expected_substr in (
                ("win32", "update_deps.ps1 -Sync"),
                ("linux", "update_deps.sh --sync"),
            ):
                log = logging.getLogger(f"test_check_updates_{plat}")
                with mock.patch.object(check_updates.sys, "platform", plat), \
                     mock.patch.object(check_updates, "run_dependency_check", return_value=fake_cp), \
                     self.assertLogs(log, level="WARNING") as captured:
                    rc = check_updates._run_check_body(log=log, marker=marker, timeout_s=10.0)
                self.assertEqual(rc, 2)
                self.assertTrue(
                    any(expected_substr in msg for msg in captured.output),
                    f"Expected {expected_substr!r} in {captured.output}",
                )


class ShellScriptsTests(unittest.TestCase):
    SHELL_SCRIPTS = (
        SCRIPTS_DIR / "update_deps.sh",
        SCRIPTS_DIR / "build_kreuzberg_gpu.sh",
        SCRIPTS_DIR / "setup_nemotron_venv.sh",
    )

    def test_bash_syntax_valid(self) -> None:
        res = subprocess.run(
            ["bash", "-n", *(str(p) for p in self.SHELL_SCRIPTS)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, msg=res.stderr)

    def test_help_outputs(self) -> None:
        expected_flags = {
            "update_deps.sh": ("--no-sync", "--rebuild-kreuzberg-gpu", "--nemotron", "--no-upgrade"),
            "build_kreuzberg_gpu.sh": ("--tag", "--version", "--no-install"),
            "setup_nemotron_venv.sh": ("--upgrade", "--download-model"),
        }
        for script in self.SHELL_SCRIPTS:
            res = subprocess.run(
                ["bash", str(script), "--help"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, msg=f"{script.name}: {res.stderr}")
            for flag in expected_flags[script.name]:
                self.assertIn(flag, res.stdout, msg=f"{flag} missing from {script.name} --help")

    def test_update_deps_sh_no_upgrade_and_wheel_drift_with_mock_uv(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fake_root = tmp_path / "repo"
            (fake_root / "scripts").mkdir(parents=True)
            (fake_root / "vendor" / "wheels").mkdir(parents=True)
            (fake_root / ".venv" / "bin").mkdir(parents=True)

            # Copy update_deps.sh and check_dep_conflicts.py into isolated fake repo
            for name in ("update_deps.sh", "check_dep_conflicts.py"):
                dst = fake_root / "scripts" / name
                dst.write_text((SCRIPTS_DIR / name).read_text(encoding="utf-8"), encoding="utf-8")
                dst.chmod(0o755)

            (fake_root / "requirements.in").write_text("kreuzberg\npillow\n", encoding="utf-8")
            req_txt = fake_root / "requirements.txt"
            req_txt.write_text(
                "kreuzberg==4.10.9\npillow==13.0.0\n",
                encoding="utf-8",
            )
            # Older local wheel (4.10.4) to exercise drift warning + sort -V
            (fake_root / "vendor" / "wheels" / "kreuzberg-4.10.4-cp310-abi3-manylinux_2_39_x86_64.whl").write_text(
                "", encoding="utf-8"
            )

            # Fake python in .venv/bin/python
            fake_py = fake_root / ".venv" / "bin" / "python"
            fake_py.write_text(
                "#!/usr/bin/env bash\n"
                "if [[ \"${1:-}\" == \"-c\" ]]; then\n"
                "  if [[ \"${2:-}\" == *\"version_info[1]\"* ]]; then echo 12; exit 0; fi\n"
                "  if [[ \"${2:-}\" == *\"version_info[0]\"* ]]; then echo 3.12; exit 0; fi\n"
                "  exit 0\n"
                "fi\n"
                "exec python3 \"$@\"\n",
                encoding="utf-8",
            )
            fake_py.chmod(0o755)

            # Fake uv logging commands and preserving seeded output file
            uv_log = tmp_path / "uv_calls.log"
            fake_bin = tmp_path / "bin"
            fake_bin.mkdir()
            fake_uv = fake_bin / "uv"
            fake_uv.write_text(
                f"#!/usr/bin/env bash\n"
                f"echo \"$*\" >> {str(uv_log)!r}\n"
                f"if [[ \"$1 $2\" == \"pip compile\" ]]; then\n"
                f"  out=\"\"\n"
                f"  prev=\"\"\n"
                f"  upgrade=0\n"
                f"  for a in \"$@\"; do\n"
                f"    if [[ \"$prev\" == \"--output-file\" ]]; then out=\"$a\"; fi\n"
                f"    if [[ \"$a\" == \"--upgrade\" ]]; then upgrade=1; fi\n"
                f"    prev=\"$a\"\n"
                f"  done\n"
                f"  if [[ \"$upgrade\" -eq 0 ]]; then\n"
                f"    # Assert --no-upgrade seeded the output file beforehand\n"
                f"    grep -q 'kreuzberg==4.10.9' \"$out\" || {{ echo 'MISSING_SEED' >&2; exit 9; }}\n"
                f"  else\n"
                f"    printf 'kreuzberg==4.10.9\\npillow==13.0.0\\n' > \"$out\"\n"
                f"  fi\n"
                f"  exit 0\n"
                f"fi\n"
                f"if [[ \"$1 $2\" == \"pip freeze\" ]]; then\n"
                f"  echo 'kreuzberg==4.10.9'\n"
                f"  echo 'pillow==13.0.0'\n"
                f"  echo 'pytest==8.3.0'\n"
                f"  exit 0\n"
                f"fi\n"
                f"if [[ \"$1 $2\" == \"pip list\" ]]; then\n"
                f"  exit 0\n"
                f"fi\n"
                f"exit 0\n",
                encoding="utf-8",
            )
            fake_uv.chmod(0o755)

            env = os.environ.copy()
            env["PATH"] = f"{fake_bin}:{env.get('PATH', '')}"

            # 1) Default behavior without --sync still syncs .venv
            res = subprocess.run(
                ["bash", str(fake_root / "scripts" / "update_deps.sh"), "--no-upgrade"],
                cwd=str(fake_root),
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, msg=res.stdout + "\n" + res.stderr)
            self.assertIn("differs from resolved kreuzberg==4.10.9", res.stderr)
            calls = uv_log.read_text(encoding="utf-8")
            self.assertIn("pip sync", calls)
            self.assertIn("pip install --quiet --python", calls)
            self.assertIn("pytest", calls)

            # 2) --no-sync skips pip sync
            uv_log.write_text("", encoding="utf-8")
            res_no_sync = subprocess.run(
                ["bash", str(fake_root / "scripts" / "update_deps.sh"), "--no-upgrade", "--no-sync"],
                cwd=str(fake_root),
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res_no_sync.returncode, 0, msg=res_no_sync.stdout + "\n" + res_no_sync.stderr)
            self.assertNotIn("pip sync", uv_log.read_text(encoding="utf-8"))

            # 3) --check works cleanly with default DO_SYNC=1
            res_check = subprocess.run(
                ["bash", str(fake_root / "scripts" / "update_deps.sh"), "--check"],
                cwd=str(fake_root),
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res_check.returncode, 0, msg=res_check.stdout + "\n" + res_check.stderr)

    def test_build_kreuzberg_gpu_detects_version_from_requirements(self) -> None:
        script_text = (SCRIPTS_DIR / "build_kreuzberg_gpu.sh").read_text(encoding="utf-8")
        self.assertIn("detect_kreuzberg_tag", script_text)
        self.assertIn("sort -V", script_text)

        with tempfile.TemporaryDirectory() as tmp:
            fake_root = Path(tmp)
            (fake_root / "requirements.txt").write_text("kreuzberg==4.12.1\n", encoding="utf-8")
            cmd = (
                f"ROOT={str(fake_root)!r}; "
                "detect_kreuzberg_tag() { "
                "local req_file=\"${ROOT}/requirements.txt\"; "
                "if [[ -f \"$req_file\" ]]; then "
                "local ver; "
                "ver=\"$(grep -iE '^kreuzberg==' \"$req_file\" | head -n 1 | sed -E 's/^kreuzberg==([^[:space:]#;]+).*/\\1/' || true)\"; "
                "if [[ -n \"$ver\" ]]; then echo \"v${ver#v}\"; return 0; fi; "
                "fi; echo \"v4.10.4\"; "
                "}; detect_kreuzberg_tag"
            )
            res = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, check=True)
            self.assertEqual(res.stdout.strip(), "v4.12.1")


class PowerShellUpdateScriptTests(unittest.TestCase):
    def test_update_deps_ps1_structure_and_ps51_compat(self) -> None:
        ps1_path = SCRIPTS_DIR / "update_deps.ps1"
        text = ps1_path.read_text(encoding="utf-8")
        stripped = _strip_ps_strings_and_comments(text)

        # Balanced braces, parens, and brackets outside strings/comments
        self.assertEqual(stripped.count("{"), stripped.count("}"), "Unbalanced {} in update_deps.ps1")
        self.assertEqual(stripped.count("("), stripped.count(")"), "Unbalanced () in update_deps.ps1")
        self.assertEqual(stripped.count("["), stripped.count("]"), "Unbalanced [] in update_deps.ps1")

        # No PowerShell 7-only operators
        self.assertNotIn("??", stripped)
        self.assertNotIn("&&", stripped)

        # No BOM-producing Set-Content/Out-File -Encoding UTF8
        self.assertNotRegex(text, r"(?i)(Set-Content|Out-File)[^\n]*-Encoding\s+UTF8")

        # Required capabilities present
        for needle in (
            '"pip", "compile"',
            '"pip", "sync"',
            '"--excludes"',
            "-DryRun",
            "-UpdateLock",
            "-IncludeBuild",
            "triton",
            "flet-windows.zip",
            "pynsist",
            "Write-Utf8NoBom",
        ):
            self.assertIn(needle, text, msg=f"Missing {needle!r} in update_deps.ps1")

    def test_pynsist_build_script_checks_flet_zip_version(self) -> None:
        build_ps1 = (ROOT / "build_kreuzberg_parser_pynsist.ps1").read_text(encoding="utf-8")
        self.assertIn("flet-windows.zip.version", build_ps1)
        self.assertIn("cachedZipVer -ne $fletVer", build_ps1)


if __name__ == "__main__":
    unittest.main()
