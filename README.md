### instruct 済みのテキスト埋め込みモデルの mask 位置に関しての調査

- sentence1: `Instruct: Retrieve semantically similar text\nQuery: Hello World`
- sentence2: `Instruct: Retrieve semantically similar text\nQuery: Hello`

```bash
$ ./scripts/run_instruct_mask_check.sh
+ uv run src/instruct_model_mask_check.py
attention mask:
tensor([[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0]])
  score = (embeddings[0] @ embeddings[1].T) * 100
94.67352294921875
```

上記の結果より，task_descriptionの部分も mask=1 となっていて，平均プーリングの処理対象となっていた．

