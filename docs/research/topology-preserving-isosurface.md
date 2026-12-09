# Topology-preserving isosurface extraction for the white matter boundary

Status: study note for a maintainer. It records a decision aid, not a decision.
Date of sourcing: 2026-12-09.
Related: `docs/phase5-scope.md` (section 5.4 and blocker 1), `docs/adr/003-topology-preserving-meshes.md`,
`tpt-imaging-mesh/src/marching_cubes.rs` (current baseline).

Sourcing rules used here. A claim marked **[verified]** comes from a page I fetched and read.
A claim marked **[snippet]** comes only from a search result summary. A claim marked
**[unverified]** comes from a secondary summary I could not check against the primary source,
or from my own reasoning where I say so. Nothing here is copied from any paper, page or code.

---

## 0. Summary

- The phrase "topology-preserving isosurface" covers two different problems. One is that the
  mesh must have the topology of the level set it was extracted from. The other is that the
  input segmentation must be corrected so that each white matter (WM) component has genus 0.
  An extractor alone cannot deliver the second property. The spec and ADR-003 need both.
- The current baseline (`marching_cubes.rs`) uses a 256-case table built from fixed per-face
  rules. Its tests check local consistency, closedness, manifoldness on random blobs and one
  sphere. It has no test with handles, nested shells, or a topology oracle for the 256 cases.
- Recommended first step: a hybrid. Build a phantom suite with known genus, a 256-case cube
  oracle, and a topology report (Euler characteristic, pinch count, components). Then test a
  fixed-rule extractor on digitally well-composed binary masks. Add a simple-point topology
  correction step with a recorded change budget only after that.
- Effort: the first prototype is L (3 to 6 weeks). The full 5.4 item stays XL, as
  `phase5-scope.md` says.
- Sources are thin. I read four web pages in full and one PDF's metadata. The primary papers
  for the main claims (Custódio et al. 2013, Chernyaev 1995, Nielson and Hamann 1991, Nielson
  2003, Ségonne et al. 2007) were not readable in this session. Do not freeze the design until
  they are read.

---

## 1. The problem, stated for this codebase

### 1.1 What exists now

From reading `tpt-imaging-mesh/src/marching_cubes.rs` **[verified, code read]**:

- Each cube is classified into one of 256 cases by which corners are `>= iso`.
- The triangle table `TRI_TABLE` in `mc_table.rs` is generated, not typed by hand. The
  generator (test-only `generator::case_triangles`) joins face crossings into loops and
  fan-triangulates them. Saddle faces always cut off each inside corner separately.
- The module doc claims neighbouring cubes agree on shared faces, so the grid-interior surface
  is watertight. The test `every_case_is_a_consistent_cut` checks local consistency only
  (each directed edge used once, boundary edges on faces, orientation).
- Output is an indexed `TriMesh`. Vertices are welded per grid edge, and vertex positions are
  transformed by the image geometry.

Tests that exist: parallel and serial slab schedules match; committed table matches generator;
empty and full cubes; a single-corner case; a 20^3 sphere is manifold, closed, orientable and
has Euler characteristic 2; agreement with marching tetrahedra on volume; a random smooth blob
is manifold and closed; vertices lie on the isosurface; physical spacing; rejects non-3-D input.

Gaps relevant to this item:

- No test with genus greater than 0, with two or more components, or with nested shells.
- No topology oracle for the 256 cases. Consistency is checked, but the topology of the output
  is not compared with the topology of the trilinear interpolant in any case.
- The saddle rule in the generator is a fixed rule. Interior cube ambiguities are resolved by
  whatever the table says. I read the code only. Whether this matches the interpolant's level
  set is **[unverified]**. It needs an oracle test (section 5).

From `docs/adr/003-topology-preserving-meshes.md` **[verified]**: the ADR accepts type-state
wrappers (`ManifoldMesh`, `ClosedMesh`, `Genus0Mesh`) and says a topology-preserving variant of
MC based on Custódio et al. should be used. Its rationale says FreeSurfer's `mris_fix_topology`
exists because standard MC produces non-manifold meshes.

From `docs/phase5-scope.md` **[verified]**: 5.4 is XL and includes the topology-preserving
isosurface, handle removal and self-intersection resolution with typed errors. Blocker 1 says
the topology guarantee for the white surface is the hardest technical item and the longest
schedule risk. It names handle removal and self-intersection as separate, harder problems.

### 1.2 What "topology-preserving" must mean

Definitions used below.

- A mesh is a closed 2-manifold if every edge is shared by exactly two faces and the faces
  around each vertex form a single disc (one fan, no pinches).
- Orientable: faces can be oriented consistently.
- Genus of a closed orientable surface with `C` components and Euler characteristic
  `chi = V - E + F` is `g = (2C - chi) / 2` in total. The target for the white surface is
  `g = 0` per component, which means `chi = 2` for each component.
- Connectivity pair: for a binary mask, the choice of adjacency (6/18/26 for foreground, the
  complementary choice for background) defines which diagonal configurations count as
  connected. Digital topology uses such a pair, not one connectivity.

Three properties are needed for a "topology-preserving" WM surface. They are separate:

1. **Manifoldness and closedness of the mesh.** Every output component is a closed, orientable
   2-manifold. No pinched vertices or edges. This is an extractor property and can be
   checked after extraction (ADR-003 type states).
2. **Topology agreement with the level set.** The output has the same components, handles and
   cavities as the isosurface of the interpolant that the extractor claims to approximate.
   The Chernyaev-line work (MC33 and asymptotic decider) targets this property **[snippet]**.
3. **Target topology of the segmentation.** Each WM component has genus 0. This is a property
   of the input mask, not of the extractor. A mask with a real handle or a segmentation
   bridge cannot give genus 0 from any extractor that keeps the mask fixed.

Property 3 is the hard part for brains. Thin bridges between hemispheres, cortical
segmentation errors and sulcal contacts create handles. Genus 0 per component is therefore a
goal the pipeline must reach by changing the mask, not by extracting it more carefully.

### 1.3 Topology preservation of the isosurface vs topology correction of the input

These are the two distinct concepts the spec and ADR-003 blur.

- **Isosurface topology preservation (extractor).** Given a scalar field `f` and threshold
  `t`, produce a mesh whose topology equals the topology of `{f = t}` as defined by the
  trilinear interpolant. Standard MC does not do this. Asymptotic decider and MC33 are
  designed for it **[snippet]**. This does not change the input.
- **Topology correction of the input (preprocessing).** Given a binary mask, change a small
  number of voxels so that each object becomes topologically a ball (genus 0, no cavities).
  Shattuck and Leahy, Han et al., Bazin and Pham, and FreeSurfer's surface-level correction
  all do some version of this **[snippet]**. It changes the segmentation, so it needs a change
  budget and a report.

Consequences:

- Extractor-only work cannot meet property 3 when the mask has handles.
- Correction-only work still leaves property 1 open unless the corrected mask also avoids
  ambiguous configurations that produce non-manifold output. A well-composed mask does this
  for the standard MC table (see section 2.2, approach B).
- A binary mask at iso 0.5 is a special case. The interpolant on each face has a diagonal
  saddle, and the decider's choice is the connectivity choice. For binary input the
  topology question is therefore a digital-topology question, not a decider question
  **[unverified, my reasoning]**.

### 1.4 Input type

The codebase's WM input is either a binary mask from tissue classification or a probability
map. Both must be supported. For a probability map, the extractor sees a continuous field and
the decider matters. For a binary mask, correction matters more. The first prototype should
say which input it accepts.

---

## 2. Candidate approaches

For each approach: the guarantee, the cost, and the known failure modes. Where a guarantee
comes from a paper I could not read, I say so.

### Approach A. Asymptotic decider or MC33 with a fixed ambiguous-case rule

What it is. Build the 33-case (or the full 256-case expanded) table of Chernyaev, then resolve
face ambiguities with the Nielson and Hamann asymptotic decider and interior ambiguities with
Chernyaev's or Natarajan's tests. A "fixed rule" variant replaces the decider with one
constant choice per configuration, as the current baseline does for saddle faces.

Sources.
- Nielson and Hamann (1991): the decider resolves face ambiguity with a bilinear test. The
  Wikipedia summary gives a 2-D form: `f(a,b) = g(a - a0)(b - b0) + d`, with the sign of `d`
  relative to the isovalue choosing the connection **[verified via Wikipedia summary, primary
  not read]**. The summary says the 3-D version is similar and only mentioned briefly.
- Chernyaev (1995): extends the table to 33 cases and handles interior ambiguities with a
  decider-based approach **[snippet and Wikipedia summary]**.
- Natarajan (1994): interior ambiguity exists; four extra subcases and a test based on
  interpolant critical points **[unverified, Wikipedia summary only]**.
- Nielson (2003): proves Chernyaev's table complete for all trilinear behaviours
  **[unverified, Wikipedia summary only]**.
- Custódio et al. (2013): found and corrected algorithmic inaccuracies that compromised
  topological correctness of MC33 implementations **[snippet and Wikipedia summary]**.
- Lewiner et al. (2003): an implementation of MC cases with topological guarantees
  **[snippet]**. The PDF I fetched returned compressed binary. Only title and author metadata
  were readable.

Guarantee. Topology agreement with the trilinear level set (property 2), if the table and
tests are right. No guarantee of genus 0, of a single component, or of anything about the mask
(property 3). The fixed-rule variant guarantees watertightness and manifoldness by
construction (the face rule is consistent across cubes). It does not guarantee property 2.

Cost. Per-cube work is O(1). Memory can be streamed by slab (the baseline already does this).
Implementation effort is moderate: the table and its oracle are the main work. The Custódio
extension page **[verified]** also notes that "=" vertices (value equal to iso) cause degenerate
triangles, so value ties need an explicit rule.

Known failure modes.
- A decider implemented from memory, or a table copied from a paper that had errors, gives
  wrong topology in a few cases. The 2013 correction work is the warning **[snippet]**.
- Ties (`value == iso`) on grid vertices need a documented rule, or the output has degenerate
  faces.
- A decider that matches the interpolant still outputs handles and extra components present
  in the mask. Property 3 is not addressed.
- The fixed-rule variant in the baseline corresponds to one digital connectivity choice for
  diagonal inside voxels (my reading: diagonal inside corners on a face are not joined, which
  makes the object 6-connected and the background 26-connected) **[unverified, my reasoning]**.
  If the mask was produced under a different connectivity, the mesh can differ from the
  segmentation's intended topology.

### Approach B. Voxel-domain topology correction before extraction

What it is. Operate on the binary mask before extraction. Two families appear in the
literature:

- Simple-point based thinning or handle filling. A voxel is simple if removing or adding it
  does not change the topology of the object or the background, under a chosen connectivity
  pair. Iterate until no simple point can be removed. Stop when the genus per component is 0.
  Digital well-composedness, a mask with no ambiguous 2x2x2 configurations, is a related
  property under which the standard MC surface of the mask is a 2-manifold
  **[unverified, from known digital topology literature I did not fetch in this session]**.
- Graph-based or fast-marching correction. Shattuck and Leahy's TCA finds handles in a graph
  built on the binary object and removes them with a maximum correction size **[snippet]**.
  Han, Xu, Braga-Neto and Prince (2002) correct topology on the binary volume with a
  multiscale graph approach **[snippet]**. Bazin and Pham (2007, see section 3) use
  fast-marching topology preservation.

Guarantee. If the mask is digitally well-composed and its components are simple-point reduced
under a fixed connectivity pair, the extracted surface is a closed manifold with the expected
genus per component **[unverified, digital topology theory, not verified in this study]**. Genus
0 needs the corrected mask to be a digital ball per component. Handle filling and removal
change the segmentation. The guarantee is about the corrected mask, not the original.

Cost. Iterative. Each simple-point test uses a 26-neighbourhood. On a 256^3 mask this may take
minutes if implemented naively **[unverified estimate]**. Correction needs a change budget
(BrainSuite's default maximum correction size is 200 voxels **[snippet]**).

Known failure modes.
- The correction changes the segmentation. It can remove real anatomy, for example a thin
  real bridge, or fill a real cavity.
- A budget that is too small leaves genus greater than 0. A budget that is too large erases
  structure. Both need reporting.
- Simple-point thinning depends on scan order unless the procedure is made deterministic.
- Correction at voxel resolution gives blocky geometry. A later smoothing step is needed, and
  smoothing can reintroduce self-intersections.

### Approach C. Extraction from a digital-topology-preserving surface (Bazin-style)

What it is. Grow or evolve a digital surface, for example by fast marching from a seed, where
each step only accepts changes that keep the object homeomorphic to its template
(topology-preserving evolution). The output surface is homeomorphic to the template by
construction. The Bazin and Pham TOADS method is the closest match I found to what the
spec's "Bazin-style" likely means **[verified via abstract]**.

Note. I searched for a "Bazin and Dehaene" digital-surface extraction paper and did not find
one. The Bazin works I found are Bazin and Pham (2007, TOADS) and Bazin, Ellingsen and Pham
(digital homeomorphisms in deformable registration) **[snippet]**. The maintainer should
confirm which paper the spec means.

Guarantee. Topology is preserved throughout evolution with respect to the template
**[verified via abstract: "topology-preserving fast marching"]**. Property 3 holds when the
template is a sphere per component. Geometry is only weakly constrained ("little constraint
over the geometry" in the abstract), so geometric accuracy needs separate checks.

Cost. Fast marching is roughly O(N log N) in voxels **[unverified, general knowledge]**. TOADS
also needs a registration step and a statistical classifier, which is much more than this
item.

Known failure modes.
- The result depends on the template and the registration. A poor template gives the wrong
  topology with a valid guarantee.
- Geometry is weakly constrained, so thickness and surface-distance metrics (phase 5.6) may
  be poor near sulci.
- The method is a full pipeline, not an extractor. Adopting it means adopting TOADS-like
  segmentation, which overlaps items 5.1 and 5.3.

### Approach D. Hybrid (recommended direction)

Pipeline.

1. Input: binary mask (or probability map thresholded at a documented level).
2. Digital-topology check. Test for ambiguous 2x2x2 configurations and report the count.
3. Correction (optional, budgeted). Simple-point based removal of handles and cavities, with a
   recorded change map and a typed error when the budget is exceeded. ADR-003's type states
   apply to the result.
4. Extraction. Fixed-rule MC on the well-composed mask (cheap, watertight), or MC33 with a
   documented decider when the input is a probability map. Both must pass the same oracle
   tests.
5. Validation. Build `ManifoldMesh`, `ClosedMesh`, `Genus0Mesh`. Each step returns a typed
   error (as ADR-003 requires) instead of silently returning a non-genus-0 mesh.
6. Only if needed, mesh-level handle removal (Ségonne-style) as an explicit last step with its
   own typed error. This is XL work and is out of the first prototype.

Why. It separates the three properties in section 1.2. It keeps each step testable. It lets
the maintainer decide the change budget as a product question. Approach B supplies property 3,
and approach A supplies property 2.

Known failure modes of the hybrid. The correction budget interacts with the segmentation
quality metrics (Dice, surface distance) in phase 5.6. The hybrid makes validation harder
because a change in the mask must be reported.

---

## 3. Sources

Key: **read** means a web page I fetched and read in substance. **PDF metadata** means only
title and author metadata were readable. **snippet** means a search summary only. **not
retrieved** means the page could not be fetched.

| ID | Citation | URL | Status | What it contributes |
|----|----------|-----|--------|---------------------|
| S1 | Custódio, L., Etiene, T., Pesco, S., Silva, C. (2013). "Practical considerations on Marching Cubes 33 topological correctness." Computers & Graphics 37(7): 840–850. doi:10.1016/j.cag.2013.04.004 | Cited on https://en.wikipedia.org/wiki/Marching_cubes | read (secondary) / paper not retrieved | Notes and corrects algorithmic inaccuracies that compromised topological correctness of MC33. The specific corrections are **[unverified]**. The spec's "Custódio et al." most likely means this paper. |
| S2 | Custódio, L., Pesco, S., Silva, C. "An Extended Triangulation to the Marching Cubes 33 Algorithm." Venue and year not given on the page. | https://liscustodio.github.io/ExtendedMC33 | **read** | Labels grid vertices +, -, = against the isovalue. "=" avoids degenerate triangles while keeping topology. No references listed, no licence statement. Offers downloads of MC case tables (https://liscustodio.github.io/C_MC33/MarchingCubes_cases.zip) and random closed grids (https://liscustodio.github.io/tcie/Closed_Surfaces_1000.tar.gz). Not downloaded. Their licence is unknown; do not copy them. |
| S3 | Lorensen, W., Cline, H. (1987). "Marching Cubes: a high resolution 3D surface construction algorithm." SIGGRAPH 1987. | Cited on Wikipedia | not retrieved | Original 15-case table. Wikipedia says Durst (1988) noted the table was incomplete **[unverified]**. |
| S4 | Nielson, G., Hamann, B. (1991). "The asymptotic decider: resolving the ambiguity in marching cubes." Proc. IEEE Visualization '91, pp. 83–91. | https://en.wikipedia.org/wiki/Asymptotic_decider | **read** (secondary) / paper not retrieved | Decides face ambiguity from the sign of a bilinear saddle value, using hyperbolic isolines. The page gives the 2-D form and says the 3-D case is similar. Primary paper not read. |
| S5 | Chernyaev, E. V. (1995). "Marching Cubes 33: construction of topologically correct isosurfaces." CERN-CN-95-17, GRAPHICON '95. | https://repository.cern/records/7zfxg-q0t96 ; https://cds.cern.ch/record/292771 | not retrieved (CERN CDS returned a bot-check page) | Extends the table to 33 cases and handles interior ambiguity with a decider-based approach **[snippet, Wikipedia]**. |
| S6 | Nielson, G. M. (2003). "On marching cubes." IEEE TVCG 9(3): 283–297. doi:10.1109/TVCG.2003.1207437 | Cited on Wikipedia | not retrieved | Proves Chernyaev's table complete for trilinear behaviours **[unverified, Wikipedia]**. |
| S7 | Lewiner, T., Lopes, H., Vieira, A. W., Tavares, G. (2003). "Efficient implementation of Marching Cubes' cases with topological guarantees." J. Graphics Tools 8(2): 1–15. doi:10.1080/10867651.2003.10487582 | https://www.cin.ufpe.br/~sbm/CGartigos/marching_cubes_jgt.pdf | **PDF metadata only** | Title and authors confirmed from file metadata. The PDF's internal text was compressed and unreadable. Contribution otherwise **[snippet]**. Licence of any companion code is unknown. |
| S8 | Natarajan, B. K. (1994). Interior ambiguity in marching cubes. | Cited on Wikipedia | not retrieved | Adds four subcases and a critical-point test for interior ambiguity **[unverified]**. |
| S9 | Bazin, P.-L., Pham, D. L. (2007). "Topology-preserving tissue classification of magnetic resonance brain images." IEEE TMI 26(4): 487–496. doi:10.1109/TMI.2007.893283 | https://scholar.usuhs.edu/en/publications/topology-preserving-tissue-classification-of-magnetic-resonance-b/ | **read** (abstract page only) | TOADS: statistical classification, topology-preserving fast marching and registration to a template. Yields a cortical surface with spherical topology. Validated on simulated and real images. Full text not read. The abstract page did not mention topology templates or simple points. |
| S10 | Bazin, P.-L., Pham, D. L. (2007). Topology correction of segmented medical images via fast marching. Computer Methods and Programs in Biomedicine. | Search result only | snippet | Fast-marching topology correction on segmented images **[snippet]**. Exact title and year **[unverified]**. |
| S11 | Han, X., Xu, C., Braga-Neto, U., Prince, J. L. (2002). "Topology correction in brain cortex segmentation using a multiscale, graph-based approach." IEEE TMI 21(2): 109–121. | Search result only | snippet | Graph-based topology correction on the binary volume, multiscale **[snippet]**. |
| S12 | Ségonne, F., Pacheco, J., Fischl, B. (2007). "Geometrically accurate topology-correction of cortical surfaces using nonseparating loops." IEEE TMI. | https://surfer.nmr.mgh.harvard.edu/ftp/articles/IEEE.TMI.segonne.2007.separating.loops.pdf (not fetched) | snippet | Opens and seals the surface along nonseparating loops, chosen in a Bayesian framework using MRI intensity and curvature. This is FreeSurfer's approach. A deep-learning paper summary says topology correction takes about 70% of WM surface reconstruction time **[unverified]**. |
| S13 | Ségonne, F., et al. (2007). "Active contours under topology control: genus preserving level sets." IJCV. | https://surfer.nmr.mgh.harvard.edu/ftp/articles/2007/2007_-_Segonne_-_International_Journal_of_Computer_Vision.pdf | **not retrieved** (HTTP 404) | Level-set evolution with genus control **[snippet]**. |
| S14 | Shattuck, D. W., Leahy, R. M. (2001). Cortical topology correction (graph-based, BrainSuite TCA). | https://brainsuite.org/processing/surfaceextraction/tca/ ; https://neuroimage.usc.edu/neuro/BrainSuite | snippet | Graph-based correction that gives sphere topology for a binary object. Default maximum correction size 200 voxels, minimum 1 **[snippet]**. The BrainSuite page footer says "GPL licensed" **[snippet]**. |
| S15 | Wikipedia, "Marching cubes" | https://en.wikipedia.org/wiki/Marching_cubes | **read** (secondary) | Summary of the ambiguity history (S3, S4, S5, S6, S7, S8, S1) with references. Use only as a pointer to primary sources. Licence is CC BY-SA, so text must not be copied. |
| S16 | Wikipedia, "Asymptotic decider" | https://en.wikipedia.org/wiki/Asymptotic_decider | **read** (secondary) | 2-D form of the decider and its references. Same caveat as S15. |

Pages that could not be fetched or read:

- PubMed (cookie wall) for S11.
- PMC pages for the Bazin and Pham 2007 full text, and the second Bazin and Pham page
  (`PMC2562468`, `PMC2805029`) returned bot-check pages.
- CERN CDS (S5) returned a bot-check page.
- Ségonne FS.pdf and the Lewiner and Chernyaev PDFs returned compressed binary data.
- Ségonne IJCV (S13) returned HTTP 404.

Sources read in substance: 4 web pages (S2, S4 via Wikipedia, S9, S15, S16 counted as
secondary). One PDF had only metadata (S7). About 7 more are known only from search snippets.
This is fewer than the spec wanted. The primary papers for the core claims are still needed.

Citation check. The spec cites "Custódio et al." without a year or title. The paper most likely
meant is Custódio, Etiene, Pesco, Silva (2013), S1 above. Its text was not retrieved, so the maintainer
should confirm the reference before the design freeze.

---

## 4. Recommendation

### 4.1 Direction

Adopt approach D (hybrid), in this order:

1. Phantoms and an oracle first (section 5). This is independent of any decision and makes
   every later approach measurable.
2. Fixed-rule extraction on digitally well-composed binary masks, with the topology report.
   This is the cheapest path to property 1 and tests property 2 for binary input.
3. Simple-point topology correction with a recorded change budget (property 3). Only after
   step 2 passes.
4. A probability-map path with MC33 and a documented decider, tested against the same oracle.
   Only after the oracle is trusted.
5. Mesh-level handle removal and self-intersection resolution. Out of scope for the first
   prototype (XL, as in phase 5).

### 4.2 Prototype to build first

A Rust-side prototype in a new module inside `tpt-imaging-mesh` (or a sibling crate). It must
not change existing public API until it passes the tests.

- Input: a 3-D `Image<u8>` or `Image<f32>` with a documented threshold.
- Output: the existing `TriMesh` plus a topology report:
  `{components, V, E, F, chi, genus_per_component, pinch_vertices, non_manifold_edges,
  changed_voxels}`.
- Phantom generator in test code (not in `phantom.rs` until stable): solid torus, sphere with
  k handles (k = 1, 2, 3), two disjoint spheres, two spheres touching at one voxel (the
  26-connectivity pinch), nested shells (outer shell with inner shell as a cavity), a sphere
  with a cavity and a handle, and random blobs with a fixed seed.
- The 256-case oracle: for each binary 2x2x2 configuration, place it in a padded grid so the
  cube's surface is interior. Run the extractor for each of the 256 cases under the chosen
  connectivity. Compare the resulting surface topology with an oracle (see section 5.2).

### 4.3 Test cases

Phantoms (each run for several resolutions, e.g. 32^3, 64^3 and 128^3, with the surface away
from the image border):

- Sphere: genus 0, one component, chi = 2.
- Solid torus: genus 1, chi = 0.
- Sphere with k handles: genus k, chi = 2 - 2k.
- Two disjoint spheres: two components, genus 0 each, total chi = 4.
- Two spheres touching at one voxel: must not produce a pinch (tests the connectivity choice).
- Nested shells: outer genus 0 plus a cavity, giving two boundary components, each genus 0.
- Random blobs with a fixed seed (as in the current tests), checked against the oracle.
- The 256 single-cube configurations, with 6-connected and 26-connected interpretations.
- Probability-map variants of the sphere and torus with noise, to test the decider path.

Real data (not in the repository): a WM mask from a user-supplied T1 run, checked for
component count and genus before and after correction. The data licence is the user's
responsibility (section 6).

### 4.4 Success criteria

Pass/fail, all on every test:

1. Every output component is a closed, orientable 2-manifold: every edge in exactly two faces
   with opposite directions, and a single disc fan at every vertex. Zero pinch vertices.
2. Each output component has the expected genus. The expected value is taken from the
   phantom definition, not from the output.
3. The 256-case oracle agrees for all cases under the declared connectivity pair.
4. Correction (if run) changes no more voxels than the declared budget, and the corrected mask
   has no removable simple point under the declared pair.
5. Sphere geometry: maximum distance from the analytic surface below 0.5 voxel, and volume
   relative error below 5%. The current test uses 10%; tighten it in the new prototype.

Measured, not pass/fail, at first: wall time and peak memory at 256^3, change count on real
data, and the segmentation metrics from phase 5.6.

---

## 5. Oracle design

### 5.1 Phantom oracle

Phantoms have known genus by construction. No output is used to define the expected result.

### 5.2 Cube oracle for the 256 cases

For a single cube with corner signs given, the expected surface is the boundary of the set of
inside points under the declared connectivity. Derive the expected topology by one of:

- A brute-force evaluation on a fine subdivision of the trilinear interpolant (for the
  continuous decider path). Its own discretisation error must be stated.
- A direct digital-topology count of the binary configuration (for the binary path). This
  needs no interpolation, so it is exact.

Both oracles are my proposal **[unverified as a method, my design]**. The maintainer should
check the literature for a published cube oracle (Nielson 2003 and the Custódio cases are the
likely starting points, but I did not read them).

---

## 6. Risks, open questions and licence checks

### 6.1 Risks

- Primary sources not read. The core claims (MC33 completeness, decider rule, Custódio's
  corrections) rest on secondary summaries. Implementing from wrong summaries is the highest
  risk. Mitigation: obtain S1, S4, S5, S6 and S7 in full before the design freeze.
- Implementation errors in MC33-type tables are documented (S1). Mitigation: oracle tests
  and an independent check of each case.
- The input may not be genus 0 per component, and genus 0 may not be reachable without
  changing the segmentation. Mitigation: explicit change budget and a typed error.
- Real anatomy versus segmentation error. A handle may be real. Mitigation: report changes
  and keep them reviewable.
- Scale. Simple-point correction on 256^3 could be slow. Mitigation: profile early, as blocker
  6 in phase 5 asks.
- Geometry after voxel-level correction is blocky. Mitigation: smoothing with a
  self-intersection check. Self-intersection is a separate item in 5.4.
- ADR-003's rationale conflates property 1 and property 3. The ADR should be revised to say
  that a topology-preserving extractor alone does not give genus 0 on masks with handles.

### 6.2 Open questions

- Which input does the pipeline accept first: binary or probability?
- What change budget is acceptable, and who decides it?
- Which connectivity pair does the segmentation use? The baseline's saddle rule implies a
  specific pair (section 2, approach A) which must match.
- Which paper does the spec's "Bazin-style" surface extraction mean? I found TOADS
  (Bazin and Pham 2007) only.
- Is the spec's "Custódio et al." the 2013 Computers & Graphics paper (S1) or the extended
  triangulation page (S2)? The spec cites no year.
- Should genus 0 be checked per hemisphere, per WM component, or both?

### 6.3 Licence and reuse checks

Rule: implement only from published algorithms. Do not copy code, tables, figures or
text. The points below are my reading of what I could see, not legal advice.

- Papers (S1, S4 to S8, S9 to S13). Published under the publisher's terms. Reading to
  implement the method is the normal use. Check each publisher's reuse terms before
  copying any table or figure into the repository.
- Custódio extension page (S2). Offers case tables and random grids for download. No licence
  statement found. Do not copy the case tables into the repository. Derive the table with the
  project's own generator, as the baseline already does.
- Lewiner et al. implementation (S7). Any companion code licence is unknown. Do not copy it.
- BrainSuite TCA (S14). The site footer says GPL. Do not read the code to derive an
  implementation (clean-room use is the safe path). Do not copy any code. If the project were
  to link GPL code, that would change its licence position, which is a decision for the
  maintainer.
- FreeSurfer (S12). Separate licence (phase5 blocker 4). Do not copy code or outputs.
- Wikipedia (S15, S16). CC BY-SA. Cite only, do not copy text.
- Chernyaev's CERN report (S5). Check CERN's terms before quoting.

Items that need a licence check before work starts: the Custódio download page licence, any
companion code for Lewiner et al., and BrainSuite's exact licence and version.

---

## 7. Effort estimate

Using the S/M/L/XL definitions in `docs/phase5-scope.md` (S up to 1 week, M 1 to 3 weeks,
L 3 to 6 weeks, XL more than 6 weeks), for one experienced developer:

| Work | Size | Notes |
|------|------|-------|
| Read primary sources, decide the approach | S | Blocked on access to S1, S4 to S7. May be longer if they must be obtained. |
| Phantom suite, topology report, 256-case oracle | M | Test-heavy but independent of algorithm choice. |
| Fixed-rule extraction on well-composed masks, with tests | M | Builds on the existing `marching_cubes.rs`. |
| Simple-point correction with change budget | M to L | Depends on the connectivity decision and performance at 256^3. |
| Probability-map path with MC33 and decider | M | Only after the oracle is trusted. |
| Typed errors and type-state integration (ADR-003) | S to M | Mostly wiring. |
| Mesh-level handle removal and self-intersection | XL | Out of the first prototype. |

First prototype (phantoms, oracle, fixed-rule extraction on well-composed binary masks, topology
report): L overall. Full 5.4 item: XL, as `docs/phase5-scope.md` states.

---

## 8. Next steps for the maintainer

1. Confirm which Custódio paper the spec means (section 6.2).
2. Obtain S1, S4, S5, S6 and S7 in full. Read them before the design freeze.
3. Confirm the connectivity pair the segmentation uses.
4. Approve the phantom list and the success criteria in section 4.4.
5. Revise ADR-003's rationale as described in section 6.1.
6. Start with the phantom suite and the topology report. Do not change the public API until
   they pass.
