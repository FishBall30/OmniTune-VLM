# Contributing

Run `python -m ruff check data_pipeline scripts eval tests exercises`, `python -m pytest -q`, and `python -m scripts.smoke` before submitting a change. Describe the problem, behavioral change, actual test command, and remaining limitations. CPU synthetic checks do not establish GPU training correctness.

Never commit private data, API keys, model weights, or unlicensed third-party assets. Keep failed experiment logs, separate validation from final test sets, and attach dataset/model revisions to empirical claims. Use a new output directory for every training run. Do not alter timestamps or manufacture daily commits.
