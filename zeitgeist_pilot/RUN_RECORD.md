# Run record: blind narrator development pilot

- **Date:** 25 December 2026, about 18:57 UTC
- **Model:** the same model in all six sessions; its identifier was given to the study owner in chat and is not recorded here
- **Client:** Claude Code CLI 2.1.358, non-interactive
- **Sessions:** six separate fresh sessions, one per case, one turn each, one attempt each. No retries, selection or edits.
- **Tools and browsing:** none. All tools, MCP servers, skills and settings files were disabled.
- **Prompt:** NARRATOR.md verbatim, an operator format note, and one case CSV. Exact text is in `prompts/`. System prompt: "You are a careful analyst."
- **Input integrity:** all seven files matched MANIFEST.sha256
- **Suspected identity:** none reported. P03 flagged low to moderate cue risk; the others low.
- **Corpus:** no corpus cards, dates or matching key were present or consulted

## Deviations

1. Each session saw one case, not all six, following the preference for a separate session per case.
2. The operator added a format note: table header, 120-200 words, single-line confidence and cue-risk fields.
3. The client automatically supplied the account email, UTC date, working-directory path and a session link. These could not be removed. Narrators were told to ignore them. No society name or project file was present in a context probe of the same configuration.
4. The operating session read all six packets and had seen project notes naming societies. It wrote no predictions, but is not blind.
5. No sampling seed was available, so a rerun may differ.

## Lock

`LOCK.sha256` covers the reports, matrix and prompts. Verify with `sha256sum -c LOCK.sha256`.
`OPERATOR_AUDIT.md` was written after the reports and must not be shown to narrators or corpus coders.
