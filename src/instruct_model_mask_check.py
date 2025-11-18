import torch.nn.functional as F

from torch import Tensor
from transformers import AutoTokenizer, AutoModel


model_name = 'intfloat/multilingual-e5-large-instruct'


def average_pool(last_hidden_states: Tensor,
                 attention_mask: Tensor) -> Tensor:
    last_hidden = last_hidden_states.masked_fill(~attention_mask[..., None].bool(), 0.0)
    return last_hidden.sum(dim=1) / attention_mask.sum(dim=1)[..., None]


def get_detailed_instruct(task_description: str, query: str) -> str:
    return f'Instruct: {task_description}\nQuery: {query}'


def main():
    task = 'Retrieve semantically similar text'
    queries = [
        get_detailed_instruct(task, 'Hello World'),
        get_detailed_instruct(task, 'Hello')
    ]
    input_texts = queries

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)

    batch_dict = tokenizer(input_texts, max_length=30, padding=True, truncation=True, return_tensors='pt')

    attention_mask = batch_dict["attention_mask"]
    print(f"attention mask:\n{attention_mask}")

    outputs = model(**batch_dict)
    embeddings = average_pool(outputs.last_hidden_state, batch_dict['attention_mask'])

    embeddings = F.normalize(embeddings, p=2, dim=1)
    score = (embeddings[0] @ embeddings[1].T) * 100
    print(score.tolist())


if __name__ == "__main__":
    main()
