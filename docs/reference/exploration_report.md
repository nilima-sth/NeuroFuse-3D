# Clinical Data Exploration -- OASIS-3 UDS Tables

## `OASIS3_UDSa1_participant_demo.csv`
- **Rows:** 8499  **Columns:** 14
- **All columns:** `OASISID`, `OASIS_session_label`, `days_to_visit`, `age at visit`, `REASON`, `REFER`, `LEARNED`, `PRESTAT`, `PRESPART`, `LIVSIT`, `LIVSITUA`, `INDEPEND`, `RESIDENC`, `MARISTAT`

**Missing values (top 15 by % missing):**

| Column | Missing Count | Missing % |
|---|---|---|
| `LEARNED` | 8303 | 97.69% |
| `REFER` | 7543 | 88.75% |
| `PRESTAT` | 7185 | 84.54% |
| `PRESPART` | 7185 | 84.54% |
| `REASON` | 7185 | 84.54% |
| `LIVSITUA` | 4854 | 57.11% |
| `LIVSIT` | 4470 | 52.59% |
| `INDEPEND` | 827 | 9.73% |
| `MARISTAT` | 826 | 9.72% |
| `RESIDENC` | 428 | 5.04% |
| `days_to_visit` | 0 | 0.0% |
| `age at visit` | 0 | 0.0% |
| `OASISID` | 0 | 0.0% |
| `OASIS_session_label` | 0 | 0.0% |

**Join/tracking keys present:** `OASISID`, `OASIS_session_label`, `days_to_visit`, `age at visit`

**Candidate high-value features:**

| Feature | Column(s) checked | Status |
|---|---|---|
| Age | `age at visit` | present, 0.0% missing | n=8499  min=42.50  mean=74.39  max=100.55  std=8.49 |
| Sex | SEX, sex | NOT PRESENT |
| Education (years) | EDUC, educ | NOT PRESENT |
| APOE | APOE, apoe, NPAPOE | NOT PRESENT |
| Subject/session keys | `OASISID` | present, 0.0% missing | value_counts(top5)={'OAS30446': 32, 'OAS30936': 31, 'OAS30393': 30, 'OAS30675': 30, 'OAS30194': 28} |
| Subject/session keys | `OASIS_session_label` | present, 0.0% missing | value_counts(top5)={'OAS30001_UDSa1_d0000': 1, 'OAS30001_UDSa1_d0339': 1, 'OAS30001_UDSa1_d0722': 1, 'OAS30001_UDSa1_d1106': 1, 'OAS30001_UDSa1_d1456': 1} |
| Subject/session keys | `days_to_visit` | present, 0.0% missing | n=8499  min=0.00  mean=2048.00  max=12334.00  std=1901.43 |

## `OASIS3_UDSb4_cdr.csv`
- **Rows:** 8626  **Columns:** 23
- **All columns:** `OASISID`, `OASIS_session_label`, `days_to_visit`, `age at visit`, `MMSE`, `memory`, `orient`, `judgment`, `commun`, `homehobb`, `perscare`, `CDRSUM`, `CDRTOT`, `dx1_code`, `dx2_code`, `dx3_code`, `dx4_code`, `dx5_code`, `dx1`, `dx2`, `dx3`, `dx4`, `dx5`

**Missing values (top 15 by % missing):**

| Column | Missing Count | Missing % |
|---|---|---|
| `dx5_code` | 8561 | 99.25% |
| `dx4_code` | 8378 | 97.12% |
| `dx3_code` | 7745 | 89.79% |
| `dx2_code` | 5603 | 64.95% |
| `MMSE` | 1033 | 11.98% |
| `dx1_code` | 166 | 1.92% |
| `memory` | 6 | 0.07% |
| `homehobb` | 6 | 0.07% |
| `CDRSUM` | 6 | 0.07% |
| `judgment` | 6 | 0.07% |
| `commun` | 6 | 0.07% |
| `orient` | 6 | 0.07% |
| `perscare` | 6 | 0.07% |
| `CDRTOT` | 1 | 0.01% |
| `dx1` | 1 | 0.01% |

**Join/tracking keys present:** `OASISID`, `OASIS_session_label`, `days_to_visit`, `age at visit`

**Candidate high-value features:**

| Feature | Column(s) checked | Status |
|---|---|---|
| Global CDR | `CDRTOT` | present, 0.01% missing | n=8625  min=0.00  mean=0.19  max=3.00  std=0.40 |
| CDR Sum of Boxes | `CDRSUM` | present, 0.07% missing | n=8620  min=0.00  mean=0.93  max=18.00  std=2.25 |
| MMSE (duplicated here) | `MMSE` | present, 11.98% missing | n=7593  min=0.00  mean=28.11  max=30.00  std=3.02 |
| CDR Memory subscore | `memory` | present, 0.07% missing | n=8620  min=0.00  mean=0.20  max=3.00  std=0.44 |
| CDR Orientation subscore | `orient` | present, 0.07% missing | n=8620  min=0.00  mean=0.15  max=3.00  std=0.40 |
| CDR Judgment/Problem Solving subscore | `judgment` | present, 0.07% missing | n=8620  min=0.00  mean=0.19  max=3.00  std=0.43 |
| CDR Community Affairs subscore | `commun` | present, 0.07% missing | n=8620  min=0.00  mean=0.15  max=3.00  std=0.41 |
| CDR Home/Hobbies subscore | `homehobb` | present, 0.07% missing | n=8620  min=0.00  mean=0.17  max=3.00  std=0.44 |
| CDR Personal Care subscore | `perscare` | present, 0.07% missing | n=8620  min=0.00  mean=0.08  max=3.00  std=0.33 |
| Subject/session keys | `OASISID` | present, 0.0% missing | value_counts(top5)={'OAS30446': 32, 'OAS30936': 31, 'OAS30393': 30, 'OAS30675': 30, 'OAS30194': 28} |
| Subject/session keys | `OASIS_session_label` | present, 0.0% missing | value_counts(top5)={'OAS30001_UDSb4_d0000': 1, 'OAS30001_UDSb4_d0339': 1, 'OAS30001_UDSb4_d0722': 1, 'OAS30001_UDSb4_d1106': 1, 'OAS30001_UDSb4_d1456': 1} |
| Subject/session keys | `days_to_visit` | present, 0.0% missing | n=8626  min=-39520.00  mean=2031.11  max=12334.00  std=1951.17 |

## `OASIS3_UDSc1_cognitive_assessments.csv`
- **Rows:** 7924  **Columns:** 107
- **All columns:** `OASISID`, `OASIS_session_label`, `days_to_visit`, `age at visit`, `PSY019`, `PSY021`, `SIM`, `ANIMALS`, `VEG`, `mentcont`, `asscmem`, `srtfree`, `srttotal`, `digfor`, `digback`, `digsym`, `tma`, `tmb`, `bnt`, `LOGIMEM`, `MEMUNITS`, `lettnum`, `simon`, `simonnumber`, `switchCV`, `switchmixed`, `switch`, `inform`, `logmem`, `pairs`, `block`, `lmdelay`, `line`, `slosson`, `DIGIF`, `DIGIB`, `TRAILA`, `PSY003`, `udsbentc`, `udsbentd`, `udsbenrs`, `udsverfc`, `udsverfn`, `udsvernf`, `udsverlc`, `udsverlr`, `udsverln`, `udsvertn`, `udsverte`, `udsverti`, `craftvrs`, `crafturs`, `craftdvr`, `craftdre`, `craftdti`, `craftcue`, `minttots`, `minttotw`, `mintscng`, `mintscnc`, `mintpcng`, `mintpcnc`, `digforct`, `digforsl`, `digbacct`, `digbacls`, `place_r`, `numsym`, `mocacomp`, `mocareas`, `mocaloc`, `mocalan`, `mocalanx`, `mocavis`, `mocahear`, `mocatots`, `mocatrai`, `mocacube`, `mocacloc`, `mocaclon`, `mocacloh`, `mocanami`, `mocaregi`, `mocadigi`, `mocalett`, `mocaser7`, `mocarepe`, `mocaflue`, `mocaabst`, `mocarecn`, `mocarecc`, `mocarecr`, `mocaordt`, `mocaormo`, `mocaoryr`, `mocaordy`, `mocaorpl`, `mocaorct`, `trigram`, `spatial`, `trailb`, `srt1f`, `srt1c`, `srt2f`, `srt2c`, `srt3f`, `srt3c`

**Missing values (top 15 by % missing):**

| Column | Missing Count | Missing % |
|---|---|---|
| `DIGIB` | 7924 | 100.0% |
| `DIGIF` | 7924 | 100.0% |
| `mocareas` | 7924 | 100.0% |
| `mocalanx` | 7924 | 100.0% |
| `slosson` | 7826 | 98.76% |
| `TRAILA` | 7780 | 98.18% |
| `PSY003` | 7779 | 98.17% |
| `numsym` | 7397 | 93.35% |
| `place_r` | 7289 | 91.99% |
| `line` | 7286 | 91.95% |
| `trigram` | 7023 | 88.63% |
| `pairs` | 7010 | 88.47% |
| `spatial` | 6993 | 88.25% |
| `mintscnc` | 6989 | 88.2% |
| `block` | 6987 | 88.18% |

**Join/tracking keys present:** `OASISID`, `OASIS_session_label`, `days_to_visit`, `age at visit`

**Candidate high-value features:**

| Feature | Column(s) checked | Status |
|---|---|---|
| MMSE | MMSE | NOT PRESENT |
| MoCA total | `mocatots` | present, 67.21% missing | n=2598  min=4.00  mean=25.02  max=30.00  std=3.99 |
| Logical Memory (immediate) | `LOGIMEM` | present, 48.14% missing | n=4109  min=0.00  mean=12.51  max=25.00  std=5.14 |
| Logical Memory (immediate) | `logmem` | present, 88.12% missing | n=941  min=3.00  mean=29.98  max=44.00  std=6.60 |
| Logical Memory (delayed) | `MEMUNITS` | present, 48.23% missing | n=4102  min=0.00  mean=11.32  max=29.00  std=5.76 |
| Logical Memory (delayed) | `lmdelay` | present, 88.12% missing | n=941  min=0.00  mean=26.27  max=44.00  std=7.85 |
| Animal Naming (semantic fluency) | `ANIMALS` | present, 1.87% missing | n=7776  min=1.00  mean=19.59  max=47.00  std=6.23 |
| Vegetable Naming | `VEG` | present, 22.06% missing | n=6176  min=0.00  mean=13.03  max=36.00  std=4.78 |
| Trail Making A (raw) | `TRAILA` | present, 98.18% missing | n=144  min=15.00  mean=33.73  max=81.00  std=13.05 |
| Trail Making A (raw) | `tma` | present, 8.93% missing | n=7216  min=10.00  mean=37.05  max=180.00  std=21.29 |
| Trail Making B (raw) | `trailb` | present, 86.35% missing | n=1082  min=19.00  mean=66.22  max=300.00  std=29.71 |
| Trail Making B (raw) | `tmb` | present, 10.87% missing | n=7063  min=19.00  mean=91.79  max=300.00  std=42.26 |
| Digit Symbol | `digsym` | present, 21.61% missing | n=6212  min=0.00  mean=45.27  max=93.00  std=13.06 |
| Digit Span Forward/Backward | `DIGIF` | present, 100.0% missing | n=0  min=nan  mean=nan  max=nan  std=nan |
| Digit Span Forward/Backward | `DIGIB` | present, 100.0% missing | n=0  min=nan  mean=nan  max=nan  std=nan |
| Digit Span Forward/Backward | `digfor` | present, 39.6% missing | n=4786  min=0.00  mean=6.68  max=8.00  std=1.13 |
| Digit Span Forward/Backward | `digback` | present, 39.69% missing | n=4779  min=0.00  mean=4.75  max=8.00  std=1.32 |
| Selective Reminding (free/total recall) | `srtfree` | present, 12.59% missing | n=6926  min=0.00  mean=29.09  max=48.00  std=8.14 |
| Selective Reminding (free/total recall) | `srttotal` | present, 12.63% missing | n=6923  min=3.00  mean=47.02  max=48.00  std=3.63 |
| Boston Naming Test | `bnt` | present, 39.69% missing | n=4779  min=0.00  mean=53.70  max=60.00  std=7.67 |
| Subject/session keys | `OASISID` | present, 0.0% missing | value_counts(top5)={'OAS30446': 31, 'OAS30936': 30, 'OAS30393': 29, 'OAS30675': 28, 'OAS31155': 28} |
| Subject/session keys | `OASIS_session_label` | present, 0.0% missing | value_counts(top5)={'OAS30637_psychometrics_d1920': 2, 'OAS30673_psychometrics_d5301': 2, 'OAS30735_psychometrics_d4683': 2, 'OAS30748_psychometrics_d3710': 2, 'OAS31040_psychometrics_d2263': 2} |
| Subject/session keys | `days_to_visit` | present, 0.0% missing | n=7924  min=-996.00  mean=2008.71  max=11641.00  std=1871.67 |

## `OASIS3_UDSd1_diagnoses.csv`
- **Rows:** 8499  **Columns:** 149
- **All columns:** `OASISID`, `OASIS_session_label`, `days_to_visit`, `age at visit`, `WHODIDDX`, `NORMCOG`, `DEMENTED`, `MCIAMEM`, `MCIAPLUS`, `MCIAPLAN`, `MCIAPATT`, `MCIAPEX`, `MCIAPVIS`, `MCINON1`, `MCIN1LAN`, `MCIN1ATT`, `MCIN1EX`, `MCIN1VIS`, `MCINON2`, `MCIN2LAN`, `MCIN2ATT`, `MCIN2EX`, `MCIN2VIS`, `IMPNOMCI`, `PROBAD`, `PROBADIF`, `POSSAD`, `POSSADIF`, `DLB`, `DLBIF`, `VASC`, `VASCIF`, `VASCPS`, `VASCPSIF`, `ALCDEM`, `ALCDEMIF`, `DEMUN`, `DEMUNIF`, `FTD`, `FTDIF`, `PPAPH`, `PPAPHIF`, `PNAPH`, `SEMDEMAN`, `SEMDEMAG`, `PPAOTHR`, `PSP`, `PSPIF`, `CORT`, `CORTIF`, `HUNT`, `HUNTIF`, `PRION`, `PRIONIF`, `MEDS`, `MEDSIF`, `DYSILL`, `DYSILLIF`, `DEP`, `DEPIF`, `OTHPSY`, `OTHPSYIF`, `DOWNS`, `DOWNSIF`, `PARK`, `STROKE`, `STROKIF`, `HYCEPH`, `HYCEPHIF`, `BRNINJ`, `BRNINJIF`, `NEOP`, `NEOPIF`, `COGOTH`, `COGOTHIF`, `COGOTH2`, `COGOTH2F`, `COGOTH3`, `COGOTH3F`, `hiv`, `dxmethod`, `amndem`, `pca`, `ppasyn`, `ppasynt`, `ftdsyn`, `lbdsyn`, `namndem`, `amylpet`, `amylcsf`, `fdgad`, `hippatr`, `taupetad`, `csftau`, `fdgftld`, `tpetftld`, `mrftld`, `datscan`, `othbiom`, `imaglinf`, `imaglac`, `imagmach`, `imagmich`, `imagmwmh`, `imagewmh`, `admut`, `ftldmut`, `othmut`, `alzdis`, `alzdisif`, `lbdis`, `lbdif`, `msa`, `msaif`, `ftldmo`, `ftldmoif`, `ftldnos`, `ftldnoif`, `ftldsubt`, `cvd`, `cvdif`, `prevstk`, `strokdec`, `stkimag`, `infnetw`, `infwmh`, `esstrem`, `esstreif`, `brnincte`, `epilep`, `epilepif`, `neopstat`, `hivif`, `othcog`, `othcogif`, `deptreat`, `bipoldx`, `bipoldif`, `schizop`, `schizoif`, `anxiet`, `anxietif`, `delir`, `delirif`, `ptsddx`, `ptsddxif`, `alcabuse`, `impsub`, `impsubif`

**Missing values (top 15 by % missing):**

| Column | Missing Count | Missing % |
|---|---|---|
| `hivif` | 8499 | 100.0% |
| `ftldmoif` | 8499 | 100.0% |
| `msaif` | 8499 | 100.0% |
| `PRIONIF` | 8499 | 100.0% |
| `HUNTIF` | 8499 | 100.0% |
| `delirif` | 8499 | 100.0% |
| `DOWNSIF` | 8498 | 99.99% |
| `CORTIF` | 8498 | 99.99% |
| `ptsddxif` | 8498 | 99.99% |
| `PSPIF` | 8497 | 99.98% |
| `schizoif` | 8497 | 99.98% |
| `neopstat` | 8496 | 99.96% |
| `COGOTH3F` | 8495 | 99.95% |
| `HYCEPHIF` | 8495 | 99.95% |
| `PPAPHIF` | 8494 | 99.94% |

**Join/tracking keys present:** `OASISID`, `OASIS_session_label`, `days_to_visit`, `age at visit`

**Candidate high-value features:**

| Feature | Column(s) checked | Status |
|---|---|---|
| Normal cognition flag | `NORMCOG` | present, 9.85% missing | n=7662  min=0.00  mean=0.76  max=1.00  std=0.43 |
| Dementia flag | `DEMENTED` | present, 77.93% missing | n=1876  min=0.00  mean=0.74  max=2.00  std=0.44 |
| Amnestic MCI (memory) flag | `MCIAMEM` | present, 94.36% missing | n=479  min=0.00  mean=0.17  max=1.00  std=0.38 |
| MCI (any subtype) flags | `MCIAMEM` | present, 94.36% missing | n=479  min=0.00  mean=0.17  max=1.00  std=0.38 |
| MCI (any subtype) flags | `MCIAPLUS` | present, 94.38% missing | n=478  min=0.00  mean=0.24  max=1.00  std=0.43 |
| MCI (any subtype) flags | `MCINON1` | present, 94.31% missing | n=484  min=0.00  mean=0.03  max=1.00  std=0.17 |
| MCI (any subtype) flags | `MCINON2` | present, 94.34% missing | n=481  min=0.00  mean=0.02  max=1.00  std=0.15 |
| MCI (any subtype) flags | `IMPNOMCI` | present, 94.31% missing | n=484  min=0.00  mean=0.54  max=2.00  std=0.51 |
| Probable/Possible AD flags | `PROBAD` | present, 86.69% missing | n=1131  min=0.00  mean=0.61  max=1.00  std=0.49 |
| Probable/Possible AD flags | `POSSAD` | present, 94.61% missing | n=458  min=0.00  mean=0.43  max=1.00  std=0.50 |
| Subject/session keys | `OASISID` | present, 0.0% missing | value_counts(top5)={'OAS30446': 32, 'OAS30936': 31, 'OAS30393': 30, 'OAS30675': 30, 'OAS30194': 28} |
| Subject/session keys | `OASIS_session_label` | present, 0.0% missing | value_counts(top5)={'OAS30001_UDSd1_d0000': 1, 'OAS30001_UDSd1_d0339': 1, 'OAS30001_UDSd1_d0722': 1, 'OAS30001_UDSd1_d1106': 1, 'OAS30001_UDSd1_d1456': 1} |
| Subject/session keys | `days_to_visit` | present, 0.0% missing | n=8499  min=0.00  mean=2048.00  max=12334.00  std=1901.43 |

## Cross-File Join Keys
| File | Unique OASISID | Rows | Rows/Subject (repeat visits) |
|---|---|---|---|
| `OASIS3_UDSa1_participant_demo.csv` | 1340 | 8499 | 6.34 |
| `OASIS3_UDSb4_cdr.csv` | 1378 | 8626 | 6.26 |
| `OASIS3_UDSc1_cognitive_assessments.csv` | 1340 | 7924 | 5.91 |
| `OASIS3_UDSd1_diagnoses.csv` | 1340 | 8499 | 6.34 |

All four files share `OASISID` + `OASIS_session_label` (+ `days_to_visit`) as the natural join key -- each row is one UDS visit for one subject, so a merge should join on subject+session (nearest-visit-in-time to the MRI scan date), not just subject, since these are longitudinal repeated-measures tables.
