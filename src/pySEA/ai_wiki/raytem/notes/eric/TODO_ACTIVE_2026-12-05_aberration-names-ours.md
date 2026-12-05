# Aberration names in our convention (rayTEM step)

- **Branch/worktree:** rayTEM `aberration-names-ours` (from `dev`).
- **Plan:** sea-pearl `src/pySEA/ai_wiki/sea_pearl/notes/eric/PLAN_2026-12-05_aberration-names-ours.md`
  (sea-eco first, then rayTEM, sea-pearl, Poseidon).

Eric, 2026-12-04/05: "I should be using our convention"; sea-eco's readers now write
`C<nm>.ax`/`.ay` (instrument-metadata INST-6).

- [ ] `Aberrations.from_metadata` reads `.ax`/`.ay` and raises on any other suffix (it took
      `.ay` and `.y` as the cosine part)
- [ ] docstrings, test, wiki, merge into `dev`
