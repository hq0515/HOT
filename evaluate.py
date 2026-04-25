import torch


def mean_average_precision(query_code, database_code, query_labels,
                           database_labels, device, topk=None):
    num_query = query_labels.shape[0]
    mean_AP = 0.0

    for i in range(num_query):
        retrieval = (query_labels[i, :] @ database_labels.t() > 0).float()
        hamming_dist = 0.5 * (database_code.shape[1] - query_code[i, :] @ database_code.t())
        retrieval = retrieval[torch.argsort(hamming_dist)][:topk]

        retrieval_cnt = retrieval.sum().int().item()
        if retrieval_cnt == 0:
            continue

        score = torch.linspace(1, retrieval_cnt, retrieval_cnt).to(device)
        index = (torch.nonzero(retrieval == 1).squeeze() + 1.0).float()
        mean_AP += (score / index).mean()

    mean_AP = mean_AP / num_query
    return mean_AP
