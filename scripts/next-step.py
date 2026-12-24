"""Print only the first open HavenCore task and its indented details."""

from pathlib import Path

QUEUE = Path(__file__).resolve().parents[1] / "docs/next-steps.md"


def next_step(document: str) -> str:
    lines = document.splitlines()
    if lines.count("## Next steps") != 1:
        raise SystemExit(f"Expected one '## Next steps' heading in {QUEUE.name}")

    lines = lines[lines.index("## Next steps") + 1 :]
    for index, line in enumerate(lines):
        if line.startswith(("# ", "## ")):
            break
        if line.startswith("- [ ] "):
            item = [line.removeprefix("- [ ] ")]
            for detail in lines[index + 1 :]:
                if detail and not detail.startswith("  "):
                    break
                item.append(detail[2:])
            return "\n".join(item).rstrip()
    return ""


if __name__ == "__main__":
    prompt = next_step(QUEUE.read_text(encoding="utf-8"))
    if prompt:
        print(prompt)
