# Acoustic region retrieval in a composite pressure vessel

## Hypothesis and study population

For four fixed arrival-time channels, the magnitude of the centered time-delay vector may carry information about the source region. The primary comparison measures the effect of retaining this magnitude in nearest-neighbor retrieval. The inputs are the publisher's threshold-crossing times. Region labels describe random impact locations within each region.

The protocol was specified before reading event mappings or waveforms for regions A1–A9, B0–B9, C0–C9 and D0–D9. A0 was used to check file structure and record identity and was excluded from scoring. All 39 scored regions come from one vessel. The experiment tests the representation on data external to hypothesis development. It does not estimate cross-vessel transfer, absolute localization accuracy, first-arrival accuracy or performance with five calibration points.

## Data and event admission

Use version 1 of the pressure-vessel dataset under CC BY 4.0. Record the official URL and download status. Extract the region HDF files and the Vallen clock metadata from the archive. In HDF `TRAI_TIME_MAP`, the first layer contains zero-based waveform-pool indices and the second the four arrival times. [Source dataset](https://doi.org/10.17632/ndwr9vb53p.1) · [Clock and identity checks](ACQUISITION_ADMISSION.md)

Check that all 39 files are present, the mapping has the expected shape, indices are distinct within each event and are integers in range, times are finite and the channels share the publisher's clock. Subtract the first arrival to avoid numerical cancellation, then subtract the four-channel mean to obtain the centered vector. Use the publisher's time unit until the raw clock has been verified. Uniform positive unit conversions preserve the primary rank measures.

Within a file, connect rows that share a waveform index or have identical four-channel time tuples. Retain the earliest row of each connected group and list the remaining rows in the exclusion table. Require a nonzero centered norm and at least 40 unique valid events per region. Keep records with long delays or low signal-to-noise ratios. Stop and report unresolvable identity, clock or structural errors.

Before scoring, use mapped waveform samples only to check exact duplication between reference and query sets. Four-channel duplicates across roles stop the primary analysis. Record single-channel duplicates, resolve actual shared event identities and regenerate the prespecified split if necessary.

## Reference and query sets

Within each region, sort events by the median of the four arrival times, breaking ties by original row number. Use the first floor(N/2) unique events as labeled references and the remainder as queries. Save identities and roles before scoring. The primary direction uses earlier references and later queries. Reverse retrieval is a prespecified robustness check. Every representation uses the same labels and split, and all 39 regions appear in both roles.

## Representations and controls

1. **Raw** uses Euclidean distance between centered vectors for nearest-neighbor region retrieval.
2. **Unit** divides each centered vector by its norm. Euclidean chord distance preserves the angular ordering.
3. **Radius only** uses the absolute difference between vector norms.
4. **Shuffled radius** retains unit direction and permutes norms separately within the reference and query sets. Sort by region and original row before permuting with seed 2026102304, then use Euclidean distance between reconstructed vectors.

For a distance tie, use a tolerance of 1e-12 times the largest reference distance and score the fraction of nearest labels that match. Average queries within each region, then average regions equally. For AUC, compare same-region and other-region distances within each query and count ties as one half. Retain event- and region-level results.

Check invariance to an event-specific offset shared by all channels, invariance of Raw retrieval and AUC to scaling all features by two, and agreement between Unit and angular nearest-neighbor scores. For the label control, permute query labels as whole region blocks in 999 permutations with seed 2026102305. Keep reference labels fixed and report Raw, Unit and their difference against this null distribution.

## Primary estimate and decision criteria

The primary effect is the forward region-averaged difference in retrieval accuracy, Raw minus Unit. Bootstrap the 39 paired regional differences 10,000 times with the reference set fixed (seed 2026102303). Use a 95% percentile interval for between-region variation within this vessel.

Support for the hypothesized loss of magnitude information requires all of the following.

- Forward accuracy improves by at least 5 percentage points and the lower confidence bound exceeds zero.
- The forward AUC difference and the reverse retrieval difference are positive.
- Forward Raw exceeds shuffled radius, with a positive lower bound for the paired regional interval.
- The implementation controls pass. Check the Raw association using a one-sided region-permutation probability at or below 0.01.

Record a failed criterion or admission check as such. Retain the original split, parameters and primary endpoint. A negative result limits the supported scope, and an inconclusive interval does not establish equivalence. The result applies to this vessel and comparison.

## Outputs

Retain acquisition records, exclusions, the split, source code, per-event and per-region results, aggregate estimates and figures. The implementation uses Python 3.10, NumPy, SciPy and h5py and requires no fitting. Document implementation corrections before interpreting results.
