# Cross-system field reconstruction on development splits

See [the paired contiguous-block experiments](BLOCKS.md) for the latest study.

See [spatial holdouts and the compute audit](SPATIAL.md) for the multiscale experiments.

This local extension is independent of the running Atlas and Response studies. It needs NumPy and SciPy. The optional frozen-checkpoint diagnostic also uses the original response package and PyTorch. Invoke modules from the repository root. DATA contains HX, LDC, AR and Lake. PO_ROOT contains a PO directory. All experiments read train and val only.

~~~sh
python -B -m unittest fieldcv.test_fieldcv
python -B -m fieldcv.diagnose --root DATA --run FAIR5 --out original.json --device cuda:0
python -B -m fieldcv.diagnose --root DATA --run FAIR5 --out accurate.json --device cuda:0 --fp64
python -B -m fieldcv.calibrate --root DATA --run FAIR5 --out gate.json --device cuda:0
python -B -m fieldcv.compare --root DATA --po-root PO_ROOT --out MAIN --split --seeds 401 419 443 467 491 509 541 557 577 601
python -B -m fieldcv.compare --root DATA --po-root PO_ROOT --out UNSEEN --split --tasks HX LDC --unseen --omit-site --resample-sites --seeds 401 419 443 467 491 509 541 557 577 601
python -B -m fieldcv.paired_sites --root DATA --po-root PO_ROOT --out PAIRED
python -B -m fieldcv.summary MAIN
python -B -m fieldcv.summary UNSEEN
~~~

The shared dictionary includes ridge predictors built on observable moments, spatial moment features and, for matching grids, driver samples. Affine kernel weights sum to one. Spatial maps use two fixed scales and a constant extension. The stack controls choose a convex combination of full predictions per channel. The split model represents all full predictions using independently weighted common fields and centered contrasts. There is a zero contrast option. The split model may therefore suppress unhelpful object dependence without removing its spatial mean. The two simplex blocks are optimized jointly by 160 projected iterations. Controls include global and channelwise selection and stacking with 160 and 320 iterations. Optimization retains the best support objective starting from the same channelwise predictor. A better support objective is no guarantee on new objects.

The comparison shares raw inputs, reference indices, feature bank, sensor masks, spatial maps and fixed-design leave-one-out predictions. Each arm is charged the complete common computation plus its own fitting and prediction time. The single-thread 12-second budget is checked after each case. The metric excludes disk I/O and scoring. No equal-FLOP claim is made. For model selection only, at most 48 labeled sites per reference enter the error quadrature. Standardization uses support data. Reference labels are never returned as query inputs. Validation uses the full training channel standard deviations only as a reporting scale, then averages spatially weighted normalized RMSE within each group and gives each group equal weight.

UNSEEN removes roughly a quarter of aligned reference positions in every support object. It excludes identical locations when calibrating spatial maps. PAIRED measures errors at identical validation locations with the same number of labeled sites and reference objects in both arms. One arm retains those locations in every reference, the other omits them. The fixed-design statistics are computed on the support bank. The neural calibration instead completely recomputes each leave-one-object-out context. No cross-domain pretraining is used for split or its kernel controls. Model design has been informed by validation outcomes. The ten repeated support draws share validation objects. Summary intervals resample draws and groups and are exploratory, with no adjustment for multiple comparisons. Earlier prototypes are available via fieldcv.study and fieldcv.compare without --split.
