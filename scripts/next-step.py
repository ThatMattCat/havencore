"""Print the fresh-chat request for the first open HavenCore coding step."""

from pathlib import Path

QUEUE = Path(__file__).resolve().parents[1] / "docs/next-steps.md"


def next_step(document: str) -> str:
    lines = document.splitlines()
    if lines.count("## Next steps") != 1:
        raise SystemExit(f"Expected one '## Next steps' heading in {QUEUE.name}")

    lines = lines[lines.index("## Next steps") + 1 :]
    section = []
    for index, line in enumerate(lines):
        if line.startswith(("# ", "## ")):
            break
        if line.startswith("### "):
            # Capture the section's shared guidance and documentation links.
            section = [line]
            for intro in lines[index + 1 :]:
                if intro.startswith(("#", "- [")):
                    break
                section.append(intro)
        if line.startswith("- [ ] "):
            item = [line]
            for detail in lines[index + 1 :]:
                if detail and not detail.startswith("  "):
                    break
                item.append(detail)
            return ("\n".join(item).rstrip() + "\n\n" + "\n".join(section)).rstrip()
    return ""


def request(document: str) -> str:
    step = next_step(document)
    if not step:
        return ""
    return f"""Implement and verify one HavenCore step here.

{step}

Recheck `python3 scripts/next-step.py` in the server repo.
Check both trees. Follow both AGENTS.md files and docs/next-steps.md Workflow.
Synthetic only. No live access, deployment or real alerts.
Update affected docs. Log checks or blockers in the queue.
Commit to local `main` or reuse `work/havencore` per Workflow. No push.
After verified commits run `fresh next` once with fresh output.
Stop if paused, blocked or empty."""


if __name__ == "__main__":
    prompt = request(QUEUE.read_text(encoding="utf-8"))
    if prompt:
        print(prompt)
