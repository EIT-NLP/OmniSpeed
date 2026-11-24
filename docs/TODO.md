# TODO

English | [简体中文](TODO.zh.md)

Track confirmed maintenance work that is not yet complete. Check items off after completion and link the actual documentation update or commit;
do not label deferred work as complete or infer provenance or validation results from a file's existence.

## Complete Compression-method References and Asset Provenance

Recorded on: 2026-11-23. Scope includes paper references, public reference implementations, platform adaptation notes, and external reference assets for compression algorithms throughout the main repository,
not just `omnispeed/compressors/comparison/`. Record team reimplementations separately from external assets;
do not assume there is an original ported source package waiting to be recovered.
For the three pinned submodules, see [Third-party Components](../third_party/README.md).
Integration history and execution boundaries are retained in the [comparison provenance notice](../omnispeed/compressors/comparison/NOTICE.md).

- [ ] For each method, document papers and versions, public reference repositories and pinned commits, compared files, local implementation locations, and adaptation scope. A discovered reference implementation does not automatically establish historical code provenance; explicitly mark references not yet found.
- [ ] Check implementation descriptions for CoreMatching, DOP, Short-LVLM, and other modules. Distinguish paper references, reference code, platform rewrites, and confirmed directly adopted third-party code; do not infer copying from similarity.
- [ ] Where evidence establishes adoption of third-party code or assets, verify applicable LICENSE, NOTICE, author, and copyright statements and retain required notices. Do not replace the current LICENSE merely because an algorithm has the same name.
- [x] This release does not bundle precomputed YOPO masks. The built-in file, package-data entry, and loading selector have been removed; user-file loading and method attribution remain. Existing values are preserved outside the repository, without rewriting them or copying them into another calibration result.
- [ ] Once the complete YOPO masks are located, organize them by actual checkpoint, calibration settings, and existing validation records before deciding whether to publish. Do not infer reusability from a shared LLM architecture or invent generation records. See the current [user-provided calibration workflow](support/image/comparison_methods.md#yopo-user-provided-calibration-masks).

**MWOP is original research by the project author and collaborators**, and is not treated as an external algorithm reimplementation with uncertain provenance.
Record differences between its public version and the OmniSpeed integration in terms of versions and integration choices; differences alone do not establish implementation errors.
See [MWOP Integration](support/image/mwop_fixed_mask.md) for the current execution scope.

Write verifiable findings back to provenance notices and relevant file headers, linking the actual documentation. Record commits only after they exist.
Keep unresolved items open; do not substitute a same-named algorithm repository or the LLaVA-NeXT submodule version.
These items do not indicate confirmed license violations or a completed license compatibility review.

## Release Licensing Boundaries

The [Licensing and External Resources](reference/licensing.md) guide now distinguishes main-repository code, YOPO assets,
models/data, and dependencies. This does not mean the following items are all closed:

- [x] The project author confirmed that the team generated YOPO masks through its own analysis. They are no longer classified as external assets awaiting authorization; method and paper attribution remain. Omitting masks from this release is a scope decision pending complete artifacts, not a continuation of the old authorization concern.
- [x] The project owner confirmed that existing documentation media have the necessary usage permissions; this pending item is closed on that basis.
- Actual wheel/sdist license-file coverage validation is deferred at the project owner's request and is not a completion criterion for this round. It remains unverified; static configuration does not replace package-content inspection.
- [ ] Before redistributing an environment, weights, or data package, check actual binary builds, resource versions, and their terms. Reviewing main-repository dependency metadata does not validate such a distribution.

At the project owner's request, this round does not inspect or modify submodules or their contents; they cannot be counted as completed scope.
