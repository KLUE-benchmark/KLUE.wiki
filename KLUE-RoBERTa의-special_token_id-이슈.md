## Issue Description

첫 배포 때 `klue/roberta`의 `special_token_id`가 학습 시 `klue/roberta`와 달라서 fine-tuning 시 `special_token_id`가 모두 꼬임
- 관련 내용: https://github.com/KLUE-benchmark/KLUE/issues/17

## Why did it happen?

#### 1. `fairseq` 코드 내에 별도의 지정이 없는 경우, `special_token`과 `special_token_id` 모두 고정이 되어있음
 
```
bos: 0
pad: 1
eos: 2
unk: 3
mask: 4
```
- https://github.com/pytorch/fairseq/blob/97969ac5f52090fd172f508975a3e9069c57e1af/fairseq/data/dictionary.py#L34
- https://github.com/pytorch/fairseq/blob/0794f9ae21bb50f940ff9b1bc3f28be08dfa7b76/fairseq/tasks/masked_lm.py#L119

#### 2. 초기 `klue/roberta tokenizer`는 `BertTokenizer`를 기반으로 하고 있고 `bert`의 `special_token_index`를 그대로 사용하고 있음 (아래 참고)

```
pad: 0
unk: 1
cls: 2
sep: 3
mask: 4
```

## How we resolved

#### 1. Pretraining 때 사용된 `special_token` 순서로 `vocab.txt`를 변경

```
pad: 0 -> 1
unk: 1 -> 3
cls: 2 -> 0
sep: 3 -> 2
mask: 4 -> 4
```

#### 2. `fairseq`에서 pretraining 할 때 사용한 `bos`, `eos`를 `cls`와 `sep`으로 mapping

- `tokenizer_config.json`과 `special_tokens_map.json`에 `bos_token`과 `eos_token` 추가
  - `tokenizer_config.json`
```json
{
  "do_lower_case": false,
  "do_basic_tokenize": true,
  "never_split": null,
  "unk_token": "[UNK]",
  "sep_token": "[SEP]",
  "pad_token": "[PAD]",
  "cls_token": "[CLS]",
  "mask_token": "[MASK]",
  "bos_token": "[CLS]",
  "eos_token": "[SEP]",
  "tokenize_chinese_chars": true,
  "strip_accents": null,
  "model_max_length": 512
}
```
-
  - `special_tokens_map.json`
```json
{
  "unk_token": "[UNK]",
  "sep_token": "[SEP]",
  "pad_token": "[PAD]",
  "cls_token": "[CLS]",
  "mask_token": "[MASK]",
  "bos_token": "[CLS]",
  "eos_token": "[SEP]"
}
```