# AnyEdit experiments

## Figure 3

Use Python 3.10 or newer with NumPy and Matplotlib.

    python figures/plot_fig3_original_style.py
    python figures/export_fig3.py > fig3_by_length.csv

Both commands read `logs/fig3_anyedit_real_200.npz` from a repeat experiment. For each of 100 target lengths the red line shows the fraction of 200 examples that succeed. For the blue line, the script averages the absolute change across eight perturbations of each example, then across examples. Shading represents one standard error across examples.

## Editing and cache preparation

`logs/moments/` and `logs/projection/` contain the moment-matrix and projector preparation runs. Accuracy metrics are calculated from separate prediction files. Use the model revisions in `runner/pretest.py` and the source tree in `runner/code/`. Install PyTorch, Transformers, NumPy, PyArrow, safetensors, huggingface_hub, the sentence encoder and the ROUGE package. Place the datasets under `../../anyedit/UnKE/data` and `../../anyedit/AKEW/datasets` relative to `runner/`. Model weights and the Wikipedia snapshot must be provided locally.

    cd runner
    python -B wiki.py
    python -B moments.py 0:llama 1:qwen
    python -B moments.py combine llama
    python -B moments.py combine qwen
    python -B edited.py --devices 0:llama 1:llama 2:llama 3:llama 4:llama 5:llama 6:qwen 7:qwen --limit 1000

Adjust the device map to the available GPUs and use a fresh working directory per run. The UnKE baseline uses a separate Transformers 4.44.2 environment configured in `baseline/run.py`. Point `matched.py`, `verify_edits.py`, `verify_matched.py` and `confirm_runs.py` at the directories of the new run. Resume and matched-run modes require the exact source files and inputs recorded when the run began. Keep each run with its original code snapshot.

## ROUGE recall

For UnKEBench and AKEW-CF, the [scoring code](https://github.com/jianghoucheng/AnyEdit/blob/3e73871d6254677ffdc2a3ab81b0bff04c0566d2/experiments/summarize_uns.py#L116-L145) compares `para_prediction` to `answer`. It averages recall over the same examples for ROUGE-1, ROUGE-2 and ROUGE-L. In Tables 3 and 4, MEMIT+ corresponds to AnyEdit in Table 1, and UnKE+ corresponds to AnyEdit*.

    python summarize_rouge.py /path/to/independent_run/logs
    python summarize_rouge.py --paired /path/to/independent_run/logs

Pass the output directory of a separate scoring run containing `confirmed/results.json`, its per-example files and `overlaps/counts.csv`. These files are distinct from the cache logs. The paired command reads ROUGE-1 from the fourth field in each five-score record, reconstructs ROUGE-L recall from matching and reference counts and reports per-group means and ordering counts. The comparison tolerance is 1e-8 percentage points.
