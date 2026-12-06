### 27b_mtp_native vs 27b_mtp_hidraft
```
short_code   MATCH tok 512/512 first_diff=None tau 3.03 -> 3.012
16k_code     MATCH tok 512/512 first_diff=None tau 3.012 -> 2.943
16k_story    MATCH tok 512/512 first_diff=None tau 2.844 -> 2.829
32k_code     MATCH tok 512/512 first_diff=None tau 3.391 -> 3.346
32k_story    MATCH tok 512/512 first_diff=None tau 2.438 -> 2.438
PARITY OK 27b_mtp_native vs 27b_mtp_hidraft
```
### 27b_dflash2_native vs 27b_dflash2_hidraft
```
short_code   MATCH tok 512/512 first_diff=None tau 4.655 -> 4.613
16k_code     MATCH tok 512/512 first_diff=None tau 2.96 -> 3.368
16k_story    MATCH tok 512/512 first_diff=None tau 2.844 -> 3.048
32k_code     MATCH tok 512/512 first_diff=None tau 4.741 -> 6.564
32k_story    MATCH tok 512/512 first_diff=None tau 3.459 -> 3.908
PARITY OK 27b_dflash2_native vs 27b_dflash2_hidraft
```
### 27b_dspark_native vs 27b_dspark_native_r2
```
short_code   MATCH tok 512/512 first_diff=None tau 4.031 -> 4.031
16k_code     MATCH tok 512/512 first_diff=None tau 3.71 -> 3.71
16k_story    MATCH tok 512/512 first_diff=None tau 3.084 -> 3.084
32k_code     MATCH tok 512/512 first_diff=None tau 4.876 -> 4.876
32k_story    MATCH tok 512/512 first_diff=None tau 3.141 -> 3.141
PARITY OK 27b_dspark_native vs 27b_dspark_native_r2
```
### 27b_dspark_fa4_native vs 27b_dspark_fa4_native_r2
```
short_code   MATCH tok 512/512 first_diff=None tau 4.231 -> 4.231
16k_code     MATCH tok 512/512 first_diff=None tau 3.683 -> 3.683
16k_story    MATCH tok 512/512 first_diff=None tau 3.368 -> 3.368
32k_code     MATCH tok 512/512 first_diff=None tau 4.785 -> 4.785
32k_story    MATCH tok 512/512 first_diff=None tau 2.96 -> 2.96
PARITY OK 27b_dspark_fa4_native vs 27b_dspark_fa4_native_r2
```
### 27b_dspark_fa4_native vs 27b_dspark_fa4_hidraft
```
short_code   DIFF  tok 512/512 first_diff=151 tau 4.231 -> 3.969
16k_code     DIFF  tok 512/512 first_diff=28 tau 3.683 -> 3.436
16k_story    DIFF  tok 512/512 first_diff=67 tau 3.368 -> 2.709
32k_code     DIFF  tok 512/512 first_diff=55 tau 4.785 -> 4.376
32k_story    DIFF  tok 512/512 first_diff=24 tau 2.96 -> 3.122
PARITY FAIL 27b_dspark_fa4_native vs 27b_dspark_fa4_hidraft
```
### 27b_dspark_det_native vs 27b_dspark_det_hidraft
```
short_code   MATCH tok 512/512 first_diff=None tau 3.85 -> 3.908
16k_code     MATCH tok 512/512 first_diff=None tau 6.244 -> 6.244
16k_story    MATCH tok 512/512 first_diff=None tau 3.58 -> 3.606
32k_code     MATCH tok 512/512 first_diff=None tau 4.741 -> 4.785
32k_story    MATCH tok 512/512 first_diff=None tau 3.2 -> 3.346
PARITY OK 27b_dspark_det_native vs 27b_dspark_det_hidraft
```
### 27b_nospec vs 27b_mtp_native
```
short_code   DIFF  tok 512/512 first_diff=51 tau None -> 3.03
16k_code     DIFF  tok 512/512 first_diff=21 tau None -> 3.012
16k_story    DIFF  tok 512/512 first_diff=3 tau None -> 2.844
32k_code     DIFF  tok 512/512 first_diff=79 tau None -> 3.391
32k_story    DIFF  tok 512/512 first_diff=2 tau None -> 2.438
PARITY FAIL 27b_nospec vs 27b_mtp_native
```
### fn_mtp_native vs fn_mtp_native_r2
```
short_code   MATCH tok 512/512 first_diff=None tau 3.141 -> 3.141
16k_code     DIFF  tok 512/512 first_diff=27 tau 2.783 -> 2.844
16k_story    DIFF  tok 512/512 first_diff=7 tau 2.473 -> 2.306
32k_code     DIFF  tok 512/512 first_diff=91 tau 3.303 -> 3.18
32k_story    DIFF  tok 512/512 first_diff=16 tau 2.535 -> 2.667
PARITY FAIL fn_mtp_native vs fn_mtp_native_r2
```
### fn_mtp_native vs fn_mtp_hidraft
```
short_code   MATCH tok 512/512 first_diff=None tau 3.141 -> 3.141
16k_code     DIFF  tok 512/512 first_diff=16 tau 2.783 -> 2.96
16k_story    DIFF  tok 512/512 first_diff=7 tau 2.473 -> 2.327
32k_code     DIFF  tok 512/512 first_diff=36 tau 3.303 -> 3.16
32k_story    DIFF  tok 512/512 first_diff=57 tau 2.535 -> 2.56
PARITY FAIL fn_mtp_native vs fn_mtp_hidraft
```
### fn_nospec vs fn_mtp_native
```
short_code   DIFF  tok 512/512 first_diff=18 tau None -> 3.141
16k_code     DIFF  tok 512/512 first_diff=16 tau None -> 2.783
16k_story    DIFF  tok 512/512 first_diff=90 tau None -> 2.473
32k_code     DIFF  tok 512/512 first_diff=42 tau None -> 3.303
32k_story    DIFF  tok 512/512 first_diff=7 tau None -> 2.535
PARITY FAIL fn_nospec vs fn_mtp_native
```
### fn_det_mtp_native vs fn_det_mtp_native_r2
```
short_code   MATCH tok 512/512 first_diff=None tau 2.798 -> 2.798
16k_code     MATCH tok 512/512 first_diff=None tau 2.876 -> 2.876
16k_story    MATCH tok 512/512 first_diff=None tau 2.462 -> 2.462
32k_code     MATCH tok 512/512 first_diff=None tau 3.368 -> 3.368
32k_story    MATCH tok 512/512 first_diff=None tau 2.45 -> 2.45
PARITY OK fn_det_mtp_native vs fn_det_mtp_native_r2
```
### fn_det_mtp_native vs fn_det_mtp_hidraft
```
short_code   MATCH tok 512/512 first_diff=None tau 2.798 -> 2.783
16k_code     DIFF  tok 512/512 first_diff=62 tau 2.876 -> 2.639
16k_story    DIFF  tok 512/512 first_diff=62 tau 2.462 -> 2.338
32k_code     DIFF  tok 512/512 first_diff=91 tau 3.368 -> 3.346
32k_story    DIFF  tok 512/512 first_diff=83 tau 2.45 -> 2.415
PARITY FAIL fn_det_mtp_native vs fn_det_mtp_hidraft
```
### fn_det_mtp_native vs fn_det_mtp_native_ndt3
```
short_code   MATCH tok 512/512 first_diff=None tau 2.798 -> 2.404
16k_code     DIFF  tok 512/512 first_diff=62 tau 2.876 -> 2.296
16k_story    DIFF  tok 512/512 first_diff=35 tau 2.462 -> 2.056
32k_code     DIFF  tok 512/512 first_diff=72 tau 3.368 -> 2.639
32k_story    DIFF  tok 512/512 first_diff=48 tau 2.45 -> 2.286
PARITY FAIL fn_det_mtp_native vs fn_det_mtp_native_ndt3
```
### fn_det_mtp_native vs fn_det_mtp_native_ndt2
```
short_code   MATCH tok 512/512 first_diff=None tau 2.798 -> 1.784
16k_code     DIFF  tok 512/512 first_diff=62 tau 2.876 -> 1.803
16k_story    DIFF  tok 512/512 first_diff=35 tau 2.462 -> 1.679
32k_code     DIFF  tok 512/512 first_diff=66 tau 3.368 -> 1.862
32k_story    DIFF  tok 512/512 first_diff=78 tau 2.45 -> 1.772
PARITY FAIL fn_det_mtp_native vs fn_det_mtp_native_ndt2
```
### fn_det_nospec vs fn_det_mtp_native
```
short_code   DIFF  tok 512/512 first_diff=10 tau None -> 2.798
16k_code     DIFF  tok 512/512 first_diff=27 tau None -> 2.876
16k_story    DIFF  tok 512/512 first_diff=16 tau None -> 2.462
32k_code     DIFF  tok 512/512 first_diff=86 tau None -> 3.368
32k_story    DIFF  tok 512/512 first_diff=26 tau None -> 2.45
PARITY FAIL fn_det_nospec vs fn_det_mtp_native
```
### fn_dflash2q4_native vs fn_dflash2q4_hidraft
```
short_code   DIFF  tok 512/512 first_diff=41 tau 3.03 -> 3.03
16k_code     DIFF  tok 512/512 first_diff=23 tau 2.709 -> 2.813
16k_story    DIFF  tok 512/512 first_diff=3 tau 2.438 -> 2.188
32k_code     DIFF  tok 512/512 first_diff=22 tau 2.86 -> 3.346
32k_story    DIFF  tok 512/512 first_diff=23 tau 2.226 -> 2.306
PARITY FAIL fn_dflash2q4_native vs fn_dflash2q4_hidraft
```
