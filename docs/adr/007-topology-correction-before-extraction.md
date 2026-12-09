# ADR-007: Topology correction of the input before isosurface extraction

- **Status:** Accepted, on the evidence in `docs/research/topology-preserving-isosurface.md`. That evidence is abstract-level: titles, venues and abstracts were checked, but the full texts of Ségonne et al. (2007), Custódio et al. (2013) and Lewiner et al. (2003) have not been read. Supersedes the rationale in ADR-003.
- **Open before implementation:** the ambiguous-case rule in step 2 is still to be chosen from the full texts.

## Context

ADR-003 accepts topology-preserving mesh extraction, and the spec says it
"guarantees" a genus-0 surface. The research note shows that an isosurface
extractor only decides how to connect the voxel configuration it is given. If
the segmented mask contains a handle, a bridge or a cavity, a
topology-preserving extractor reproduces that handle. It cannot return genus 0
for that mask.

Genus 0 per white matter component therefore needs two things: a mask whose
components already have the required topology, and an extractor that keeps the
mask's topology in the surface.

## Decision

1. **Input correction.** Before extraction, correct the segmented mask so that
   each component has the required topology. Use simple-point removal and
   cavity filling under an explicit change budget. Record the voxels changed.
   If the budget is exceeded or the target genus cannot be reached, return a
   typed error. Do not silently produce a surface that fails the check.
2. **Extraction.** Extract the surface with a fixed ambiguous-case rule on
   well-composed binary masks, and verify the result with the existing
   manifold, genus and component checks. A rule that is proved correct on the
   256 cube cases is preferred. The specific rule is chosen only after the
   full texts of the primary sources are read.
3. **Guarantee wording.** The docs and API state what is checked: the output
   is manifold, and each component's genus equals the expected value on the
   tests. They do not claim a general guarantee for arbitrary input.
4. **Oracle tests.** Phantoms with known genus (sphere, solid torus, spheres
   with k handles, two components, nested shells) and an exhaustive test over
   the 256 cube configurations.

## Rationale

This matches what the research note found and keeps each guarantee to the
component that can give it. It also avoids claiming a property that the
extractor cannot provide on its own.

## Consequences

- `tpt-imaging-mesh` gains a correction step in front of extraction. It works
  on masks, so it belongs next to the segmentation code.
- ADR-003's type-state wrappers stay. They check the output, which is still
  useful.
- The FreeSurfer-style handle removal on the surface (`mris_fix_topology`) is a
  separate, later item. Its cost is the reason input correction matters.
