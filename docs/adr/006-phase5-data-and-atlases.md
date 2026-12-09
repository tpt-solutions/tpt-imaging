# ADR-006: Atlas and label data for Phase 5

- **Status:** Accepted for the default policy. The project-authored atlas option is not started and needs its own data audit.

## Context

Atlas-based skull stripping, atlas priors and parcellation need template images
and label maps. The candidates are MNI152 and the Desikan-Killiany labels. Their
licence terms have not been audited (see `todo.md`, Phase 0). FreeSurfer's
outputs cannot be redistributed by this project. Bundling any of this data
would tie the project's licence to terms we have not verified.

## Decision

1. **Default: user-supplied.** Atlas and label files are inputs to the
   pipeline, supplied by the user with their own licence. The repository does
   not contain them, does not download them, and the code does not assume their
   names or contents beyond a documented file format.
2. **Documented format.** Atlases are NIfTI volumes with a documented metadata
   sidecar (`atlas.json`: name, version, licence, source URL, space, label
   table). The pipeline records the sidecar's licence string in its output
   metadata so results are traceable.
3. **Project-authored atlas (optional, later).** The project may build its own
   template and labels from data whose licence has been audited as permissive
   (CC0, public domain, or a permissive licence). This is a separate decision
   and needs: a data licence audit with recorded terms per dataset, a documented
   provenance chain, and a review of the labelling method. Labels must not be
   derived from FreeSurfer or Desikan-Killiany outputs, because that would
   carry their licence terms into the project's data.
4. **Tests need no atlas.** Phase 5 unit and integration tests use synthetic
   phantoms with known ground truth (todo, Phase 5, 5.0). Atlas-dependent
   checks are optional and skipped when no atlas is supplied.

## Rationale

Keeping data out of the repository is the only option that avoids unverified
licence terms now. The project-authored option keeps an open path to a bundled
atlas without making it a prerequisite. Labels derived from FreeSurfer would
inherit its terms, so they are excluded explicitly.
