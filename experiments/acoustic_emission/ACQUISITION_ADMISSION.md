# Channel clocks and event identity

The admission check was specified before reading the numerical values for the 39 scored regions. In the A0 Vallen database, `ae_fieldinfo` identifies the Time unit as seconds and the factor as 1e-7. All 464 mapped arrivals matched `Time * Factor`. The four channel columns corresponded to channels 2, 4, 5 and 6. Adding one to the waveform-pool index gave the original TRAI. Of 610 raw hits, the publisher mapped 464 to 116 four-channel groups.

For each scored region, read the field definitions and Time, Chan and TRAI from the official archive's `.pridb` file and check the same relationships. Stop scoring if a record fails to match. A verified match establishes seconds for the publisher's threshold-crossing times. Physical first-arrival accuracy requires a separate reference.

The maximum interchannel span in A0 was 0.0043891 s. The associated study describes a 2 ms grouping window for conventional localization. The primary analysis retains all publisher-mapped events. A prespecified sensitivity analysis recomputes Raw and Unit on events with spans at or below 0.002 s using the original roles. Report the sensitivity analysis as unavailable if any region lacks references or queries. Report any difference in interpretation between the subset and the full analysis.
