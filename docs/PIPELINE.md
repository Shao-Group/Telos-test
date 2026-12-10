# Paper benchmark → figures

After install + bundles (`README.md`, `docs/DATA.md`):

```bash
# Main grid slice (example)
telos-repro run cross_annotation_repro -- \
  --outdir runs/cross_annotation_repro \
  --annotation-pairs gencode-gencode \
  --stage1-config configs/stage1.defaults.yaml

# Figures
telos-repro plot cross_annotation -- --root runs/cross_annotation_repro
```

Catalog: [`figures/CATALOG.md`](../figures/CATALOG.md).
