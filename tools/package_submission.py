"""Package the tracked main-branch project after report integration.

This prepares the archive only. Clean-extraction evaluation, screenshots, the
20 MB check and submission confirmation are separate manual acceptance steps.
"""
import argparse
import io
from pathlib import Path, PurePosixPath
import re
import subprocess
import tarfile
import zipfile


EXCLUDED_FILES = {
    "latex/sections/overview.tex", "latex/sections/best_practices.tex",
    "latex/sections/sample_section.tex", "latex/sections/appendix.tex",
    "latex/README.md", "latex/README_zh.md", "latex/CONTRIBUTING.md",
    "latex/docs/cover_page_sample.docx", "latex/cnn_preview.tex",
    "latex/materials-checklist.md", "report/role_a/review_notes.txt",
}
EXCLUDED_PARTS = {".git", ".pytest_cache", "__pycache__", ".venv", "venv", ".cache"}


def include_file(name):
    path = PurePosixPath(name)
    return (name not in EXCLUDED_FILES
            and not EXCLUDED_PARTS.intersection(path.parts)
            and path.suffix.lower() not in {".pyc", ".pt", ".pth", ".zip"})


def tracked_files(repo, ref):
    result = subprocess.run(
        ["git", "archive", "--format=tar", ref], cwd=repo,
        check=True, stdout=subprocess.PIPE,
    )
    with tarfile.open(fileobj=io.BytesIO(result.stdout), mode="r:") as archive:
        files = {}
        for member in archive.getmembers():
            if member.isfile() and include_file(member.name):
                with archive.extractfile(member) as stream:
                    files[member.name] = stream.read()
    return files


def check_report(files):
    source = files.get("latex/main.tex", b"").decode("utf-8")
    if not source or "latex/main.pdf" not in files:
        raise ValueError("The integrated report source and PDF must be committed first.")
    active = "\n".join(line.split("%", 1)[0] for line in source.splitlines())
    if re.search(r"\\pending\{|\\emph\{\[TODO\]|\\input\{sections/(overview|sample_section|best_practices|appendix)\.tex\}", active):
        raise ValueError("The report still contains template sections or unresolved TODOs.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref", default="main", help="merged main commit or branch")
    parser.add_argument("--cover", type=Path, help="completed <group>_Cover.pdf")
    parser.add_argument("--output", type=Path, help="new ZIP path; existing files are preserved")
    parser.add_argument("--list-only", action="store_true", help="check exclusions without writing a ZIP")
    args = parser.parse_args(argv)
    repo = Path(__file__).resolve().parents[1]
    files = tracked_files(repo, args.ref)
    if args.list_only:
        print(f"{len(files)} tracked files pass the submission exclusions; no ZIP created.")
        return
    if not args.cover or not args.output:
        parser.error("--cover and --output are required unless --list-only is used")
    if not args.cover.name.endswith("_Cover.pdf") or not args.cover.is_file():
        parser.error("--cover must be the completed <group>_Cover.pdf file")
    try:
        check_report(files)
    except ValueError as exc:
        parser.error(str(exc))
    if not args.cover.read_bytes().startswith(b"%PDF-"):
        parser.error("The cover is not a PDF")
    # Keep the README and executable project together so its documented commands work.
    with zipfile.ZipFile(args.output, "x", zipfile.ZIP_DEFLATED) as archive:
        archive.write(args.cover, args.cover.name)
        archive.writestr("README.txt", files["README.txt"])
        for name, content in files.items():
            archive.writestr("project/" + name, content)
    print(f"Prepared {args.output}. Clean-folder execution, screenshots and size verification remain pending.")


if __name__ == "__main__":
    main()
