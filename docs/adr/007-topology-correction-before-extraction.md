# ADR-007: Topology correction of the input before isosurface extraction

- **Status:** Accepted, on the evidence in `docs/research/topology-preserving-isosurface.md`. That evidence is abstract-level: titles, venues and abstracts were checked, but the full texts of Ségonne et al. (2007), Custódio et al. (2013) and Lewiner et al. (2003) have not been read. Supersedes the rationale in ADR-003.
- **Sources read so far:** Lewiner, Lopes, Vieira and Tavares (2003), *Efficient implementation of Marching Cubes' cases with topological guarantees*, J. Graphics Tools 8(2), read in full from the copy at `https://www.cin.ufpe.br/~sbm/CGartigos/marching_cubes_jgt.pdf`. Ségonne, Pacheco and Fischl (2007), IEEE TMI 26(4), DOI 10.1109/TMI.2006.887364: not yet read (the FreeSurfer PDF URL returned 404; an MGH copy is listed at `https://www.nmr.mgh.harvard.edu/node/997`).
- **Citation correction:** the "Custódio et al. (2013)" entry could not be verified. The only Custódio paper found is Custódio, Pesco and Silva (2019), an extended triangulation for Marching Cubes 33. Confirm or replace this citation before relying on it.
- **Open before implementation:** the ambiguous-case rule in step 2 is still to be chosen. Lewiner et al. show that face tests alone (the Nielson–Hamann rule) can leave cracks and wrong topology on some inputs. Their guarantee needs both face tests and interior tests, with a 730-subcase table (Chernyaev's MC33 completed by them). The licence of the original online source is unconfirmed. Found only MIT-licensed derivatives (Julia and R ports) and MIT Vega MC33 libraries, which are not Lewiner's release. Implementation staged in four steps: face decider (done, `tpt-imaging-mesh/src/mc_decider.rs`), interior test, per-case tiling verified over the 256 configurations, and wiring into marching cubes. Decision: do not copy any released code. Implement the face and interior tests in-house from the paper (ADR-005), and verify the tables ourselves by exhaustive checks on trilinear interpolants (manifold, and agreement with the topology of the trilinear level set).
- **Current code:** `tpt-imaging-mesh/src/marching_cubes.rs` uses a generated face-consistent rule. It is watertight, but it has no interior test, so it does not carry Lewiner's topology guarantee. The wording in step 3 should not claim that guarantee until a rule with the interior tests is implemented.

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
