"""Print the fresh-chat request for the first open HavenCore coding step."""

from pathlib import Path

BOARD = Path(__file__).resolve().parents[1] / "docs/havencore-project.md"


def next_step(board: str) -> str:
    try:
        queue = board.split("\n## Next steps\n", 1)[1].split("\n## ", 1)[0]
    except IndexError:
        raise SystemExit("Missing Next steps heading in the shared board") from None

    lines = queue.splitlines()
    section = []
    for index, line in enumerate(lines):
        if line.startswith("### "):
            # Capture the section's shared guidance and documentation links.
            section = [line]
            for intro in lines[index + 1:]:
                if intro.startswith(("#", "- [")):
                    break
                section.append(intro)
        if line.startswith("- [ ] "):
            item = [line]
            for detail in lines[index + 1:]:
                if detail and not detail.startswith("  "):
                    break
                item.append(detail)
            return "\n".join(item).rstrip() + "\n\n" + "\n".join(section).strip()
    return ""


if __name__ == "__main__":
    step = next_step(BOARD.read_text(encoding="utf-8"))
    if step:
        print("Implement and verify this one HavenCore step in this chat.\n")
        print(step.rstrip())
        print("""
Links are relative to the server's docs/havencore-project.md. Recheck with
`python3 scripts/next-step.py` from the server checkout before starting.
Use the current output if the queue changed. If empty, report completion.
Follow both repositories' AGENTS.md and inspect both working trees.
Read only the board's Next steps introduction, relevant decisions and
Working across checkouts. Skip completed items and deployment history
unless needed. Update the board with verification or a specific blocker.
Use synthetic fixtures. No deployment, device changes or real notifications.

The user requests a fresh chat for each camera coding step. After committing
a verified camera step, automatically use `fresh next` once with newly
generated output. Stop if the queue is complete, the user pauses the run
or input is genuinely needed.""")
