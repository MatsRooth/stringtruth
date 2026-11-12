# Incomplete 2025 records

These records were set aside from the active 2025 benchmark because they lack
at least one of a transcript, truth judgments, or a recording with the same ID.
Original IDs, row contents, and audio bytes are preserved.

The active benchmark retains 313 complete IDs and 2,071 truth judgments.
This directory contains 66 transcript rows, 18 truth rows (144 judgments),
and 26 recordings, covering 86 distinct incomplete IDs:

- 42 IDs have a transcript only.
- 6 IDs have a transcript and audio, but no truth judgments.
- 18 IDs have a transcript and truth judgments, but no audio.
- 20 IDs have audio only.

If missing parts become available, restore the matching rows to `../text` and
`../truth` and move the recording to `../wav/`. Keep this directory out of
active benchmark evaluation and corpus generation.
