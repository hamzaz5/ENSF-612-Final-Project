# ENSF 612 • MovieLens 20M
Open MovieLens_Report.pdf for the paginated report and MovieLens_Presentation.pptx for the slides and speaker notes. MovieLens_Report.docx is the editable source. LSH_spark_class_evaluated.ipynb is the executed notebook for the measured experiments.

## Reproduce the main results
1. Extract the official GroupLens MovieLens 20M archive. Open team_source/ENSF612_Preprocessing_Split_Evaluation.ipynb in Jupyter. Set DEMO=False and set DATA to the extracted folder containing ratings.csv and movies.csv. Run the setup, cleaning and split sections. The repository copy opens in demo mode; demo outputs are a worked example.
2. Place the resulting train.csv, train_positive.csv, test.csv and eligible_users.csv under ensf612_movielens in your home folder, or set MOVIELENS_SPLIT to the directory containing these four files.
3. Use Python 3.12 with the package versions listed below. Open LSH_spark_class_evaluated.ipynb and Run All. This single-machine evaluation uses pandas and SciPy. The reference Spark class and the team's separate exact pilot are included under team_source for provenance. To reproduce the benchmark threading setting, set OPENBLAS_NUM_THREADS=1 before launching Jupyter. Compilation and wall-clock times depend on host and load.
4. The notebook creates final_comparison_100 beside the inputs. Its first section recomputes the original all-neighbour comparison. Its final sections append ten-neighbour K-NN, bucket-first search, three interleaved trials, validation-only band selection and numeric star prediction under knn_candidate_first. Use the corresponding CSVs under results as the reference outputs.
5. To replay on Windows from a terminal in the project folder, the following command runs the separate four-worker architecture check. The folder after --work must be a new or disposable experiment directory; the prepare stage rewrites its own generated shard inputs.

    python four_shard_cosine.py local --work local_shards --positives "%USERPROFILE%/ensf612_movielens/train_positive.csv" --probes results/100pct_neighbours.csv --results my_shard_results

For PowerShell, substitute "$HOME/ensf612_movielens/train_positive.csv" for the quoted %USERPROFILE% path. On Linux/macOS use the same $HOME form. The local sparse-stack versions used were Python 3.12.14, NumPy 2.3.5 and the exact package pins in requirements.txt. The PySpark team notebooks additionally use PySpark 4.0.5 and Java.

## Four-machine option in the submitted source
Run prepare on a coordinator using the same --work, --positives and --probes arguments. Copy four_shard_cosine.py, manifest.npz and users-N.csv to worker N, using separate work directories on each machine. On each worker run the following once, substituting its shard ID 0, 1, 2 or 3:

    python four_shard_cosine.py worker --work local_shards --shard N

Copy partial-N.npz from each worker into the coordinator's work directory. Run:

    python four_shard_cosine.py reduce --work local_shards --results cluster_results

Compare cluster_results/four_shard_neighbours.csv with the bundled results. Capture host and timing evidence separately if running on physical nodes. The reported validation used four worker processes on one host.

## Interpret the output files
- results/comparison.csv: original unrestricted aggregation, six model/scale rows and one timing per setting.
- results/knn_candidate_first/knn_summary.csv: top-ten neighbours per seed, same 100 users and three interleaved timing trials per size. trials.csv preserves individual times and sampled Python RSS. Process memory includes retained allocations. Some preparation or validation work on the shared host can affect timings.
- results/knn_candidate_first/training_only_band_sensitivity.csv: distinct validation users selected using training data and inner temporal holdout. validation_selected_full_test.csv: one follow-up evaluation of the validation-selected setting on the previously inspected cohort. Locked five-band results remain available for direct comparison. No speed claim was measured for the selected eight-band setting.
- results/knn_candidate_first/star_prediction_summary.csv: optional numeric-rating comparison including fallback and user-mean baseline.
- results/four_shard_sizes.csv and four_shard_neighbours.csv: partition correctness evidence for 50 probe titles. No cluster speedup is claimed.

## Source and authorship
Original team inputs came from repository snapshot cc2559afe7720f779e6ce2771fcee572b9c62abc. The original LSH class is retained in team_source. The evaluated notebook adapts its projection and band-key methods and adds a local sparse scorer, matched evaluation and experimental extensions. The project used AI assistance for evaluation code, analysis and report/presentation drafting. The team should verify its understanding and follow course policies for acknowledgments. Dataset and scholarly references are in the report.

The contribution section covers Malyeka only, as requested. Before submitting on behalf of the whole group, each remaining team member should add their own verified technical contribution to the Word report and presentation. Regenerate the PDF after editing the Word source.
