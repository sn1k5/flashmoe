"""Verify the requested documentation expansion without requiring dependencies.

The baseline was measured before the 2026-12-23 expansion. Both raw characters
and lines must be at least 3x. Long duplicate paragraphs are rejected so the
check cannot be satisfied by copying the same content into every chapter.
"""
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASELINE_LINES = 937
BASELINE_CHARS = 27_533
BASELINE_NONSPACE = 23_693
REQUIRED_DEEP_GUIDES = {
    "12_attention_internals.md",
    "13_cuda_ptx_cute_internals.md",
    "14_moe_ep_internals.md",
    "15_inference_performance_lab.md",
}


def main() -> int:
    documents = sorted((ROOT / "docs").glob("*.md"))
    texts = {path.name: path.read_text() for path in documents}
    lines = sum(len(text.splitlines()) for text in texts.values())
    chars = sum(len(text) for text in texts.values())
    nonspace = sum(sum(not char.isspace() for char in text) for text in texts.values())
    ratios = (lines / BASELINE_LINES, chars / BASELINE_CHARS, nonspace / BASELINE_NONSPACE)
    missing = REQUIRED_DEEP_GUIDES - texts.keys()
    if missing:
        print("Missing deep guides:", sorted(missing))
        return 1
    if min(ratios) < 3.0:
        print("Documentation is below 3x baseline:", ratios)
        return 1

    paragraphs = []
    for name, text in texts.items():
        for paragraph in text.split("\n\n"):
            normalized = " ".join(paragraph.split())
            if len(normalized) >= 160 and not normalized.startswith(("|", "```")):
                paragraphs.append((normalized, name))
    counts = Counter(paragraph for paragraph, _ in paragraphs)
    duplicates = [paragraph for paragraph, count in counts.items() if count > 1]
    if duplicates:
        print("Duplicated long paragraphs detected:", len(duplicates))
        return 1

    learning_map = texts["00_learning_map.md"]
    if any(name not in learning_map for name in REQUIRED_DEEP_GUIDES):
        print("A deep guide is missing from docs/00_learning_map.md")
        return 1
    print(f"Documentation expansion OK: {len(documents)} files")
    print(f"Lines: {lines} ({lines / BASELINE_LINES:.2f}x baseline)")
    print(f"Characters: {chars} ({chars / BASELINE_CHARS:.2f}x baseline)")
    print(f"Non-space characters: {nonspace} ({nonspace / BASELINE_NONSPACE:.2f}x baseline)")
    print("Long-paragraph duplication check: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
