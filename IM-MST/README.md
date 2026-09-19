This repository provides the test code for IM-MST. It includes
`NIPS_TS_GECCO` as a runnable example, together with the required checkpoint
and precomputed IMR cache.

```bash
python -m pip install -r requirements.txt
```

Run from the repository root:

```bash
python main_dual.py --mode dual_test_adapt \
  --data_path ./data/NIPS_TS_GECCO/ --dataset NIPS_TS_GECCO \
  --anormly_ratio 0.1 --num_epochs 10 --patch_size 100 --batch_size 24 \
  --model_save_path ./mtc_checkpoints --device cuda:0 \
  --imr_cache_path ./imr_cache/NIPS_TS_GECCO_imr_errors.npy \
  --alpha 0.001 --adapt_iters 300 --adapt_psi 0.001 \
  --input_c 9 --output_c 9 --n_memory 10 \
  --memory_initial False --phase_type test \
  --enable_transition --transition_weight 0.005
```

Use `--device cpu` when CUDA is unavailable. The program reports Accuracy,
Precision, Recall, and F1.

Only the GECCO example is distributed with this repository. Other datasets
can be downloaded from their official sources and arranged according to the
corresponding loader in `data_factory/data_loader.py`. 
