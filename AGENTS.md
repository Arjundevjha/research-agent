# research-agent Project Rules

- **Native Runner**: Execute research workflows through `./run` or `./agent` (`uv`) rather than ad-hoc scripts.
- **Citations & Evidence**: Verify academic references with `citation_checker` / OpenAlex / arXiv before claiming source support; keep `outputs/` and `graphify-out/` out of git commits.
- **Testing**: Run `uv run pytest` before opening or updating PRs.
