"""Create a local, path-safe replay package from explicit project subtrees."""
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ("single_gate", "soft_gate", "circuits", "followup_2026-10-17",
           "projection_control_2026-10-17", "closeout_trajectories", "closeout_controls")


def main():
    out = ROOT / "output/closeout/DLGN_Reproduction.zip"
    if out.exists():
        raise FileExistsError(out)
    files = [ROOT / name for name in ("README.md", "pyproject.toml", "requirements-closeout.txt")]
    for folder, suffixes in (("src", {".py"}), ("tests", {".py"}), ("scripts", {".py"}),
                             ("configs", {".json"}), ("docs", {".md"})):
        files.extend(p for p in (ROOT / folder).rglob("*") if p.is_file() and p.suffix in suffixes)
    for folder in RESULTS:
        result = ROOT / "results" / folder
        files.extend(p for p in result.iterdir() if p.is_file() and p.suffix in {".csv", ".json", ".md", ".pt"})
        files.extend(p for p in (result / "checkpoints").rglob("*.pt") if p.is_file())
    files.extend(ROOT / "output/closeout" / name
                 for name in ("main.tex", "DLGN_Final_Report.pdf", "DLGN_Presentation.pptx"))
    with ZipFile(out, "x", compression=ZIP_DEFLATED, compresslevel=7) as archive:
        for source in sorted(set(files)):
            assert source.resolve().is_relative_to(ROOT.resolve()), source
            archive.write(source, "DLGN_closeout/" + source.relative_to(ROOT).as_posix())
    with ZipFile(out) as archive:
        assert archive.testzip() is None
        print(f"{out.name}: {len(archive.namelist())} files, {out.stat().st_size:,} bytes, CRCs checked")


if __name__ == "__main__":
    main()
