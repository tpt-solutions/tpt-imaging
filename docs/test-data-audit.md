# Test-data licence audit

Audit date: 2026-12-15. Scope: public sample imaging data for tests and examples
(see `docs/test-data.md`). Rule: only CC0, public-domain or permissive data may be
pinned in `scripts/test_data_manifest.json`.

## Result

No dataset passed. The manifest stays empty. Every source reviewed either states
no licence for its data files or carries a licence outside the allowed list.

## Sources reviewed

| Source | What the page says about the data | Outcome |
| --- | --- | --- |
| pydicom-data (github.com/pydicom/pydicom-data) | Repo LICENSE is MIT (Copyright 2020 Dicom in Python). The README states no licence for the sample DICOM files. | Blocked: data licence not stated. |
| nibabel test data (nipy.org/nibabel/legal.html) | Code is MIT. The bundled Philips PAR/REC files are "released under the PDDL version 1.0". One file, a subsampled MNI152 image, is under a McGill/MNI permissive licence. Other test data has no stated licence. | Blocked: PDDL-1.0 is not on the allowed list; the rest is unstated. |
| NIfTI-1 sample data (nifti.nimh.nih.gov) | No licence or terms statement. The page was last modified in 2006. | Blocked: no licence stated. |
| ANTs templates (github.com/ANTsX/ANTs) | Templates are on figshare with no licence given in the README. | Blocked: no licence stated. Not fetched further. |
| OpenNeuro (openneuro.org) | Default upload licence is CC0, but each dataset sets its own licence, and some OpenNeuro-derived collections are CC-BY. | Not yet audited per dataset. |

## Decisions and open questions

1. **PDDL-1.0.** The Open Data Commons Public Domain Dedication and Licence is
   effectively public domain, but it is not on the allowed list. Adding it
   needs the maintainer's approval. Until then, the nibabel PAR/REC files stay out.
2. **OpenNeuro.** The next candidate is a single OpenNeuro dataset whose page
   shows a CC0 licence, a small T1-weighted NIfTI and BIDS layout. The dataset
   page must be checked directly, because the licence is per dataset.
3. **Atlases and label data.** MNI152 and Desikan-Killiany stay user-supplied
   under ADR-006, so they are not candidates here.

## Next steps

- Check one specific OpenNeuro dataset page for CC0, record its licence URL and
  SHA-256, then pin it.
- Decide whether PDDL-1.0 joins the allowed list.
- Synthetic data remains the default for tests and examples, so nothing is blocked.

## Decision (2026-12-15)

Examples and tests use synthetic data by default. Users may bring their own
images with `scripts/fetch_test_data.py import`, which records a checksum in the
git-ignored `test-data/user/`. The shipped manifest stays empty unless a
licence-reviewed dataset is approved later. PDDL-1.0 is not added to the allowed
list.
