import pytest
import torch
from datasets import Dataset
from PIL import Image

from vidore_benchmark.evaluation.vidore_evaluators.vidore_evaluator_beir import BEIRDataset, ViDoReEvaluatorBEIR
from vidore_benchmark.retrievers.base_vision_retriever import BaseVisionRetriever


@pytest.fixture
def mock_beir_dataset() -> BEIRDataset:
    corpus = Dataset.from_dict(
        {
            "corpus-id": [1, 2, 3, 4],
            "image": [Image.new("RGB", (10, 10)) for _ in range(4)],
            "text_description": ["desc1", "desc2", "desc3", "desc4"],
        }
    )

    queries = Dataset.from_dict(
        {
            "query-id": [1, 2],
            "query": ["query1", "query2"],
        }
    )

    qrels = Dataset.from_dict(
        {
            "query-id": [1, 1, 2],
            "corpus-id": [1, 2, 3],
            "score": [1, 1, 1],
        }
    )

    return BEIRDataset(corpus=corpus, queries=queries, qrels=qrels)


@pytest.fixture
def evaluator(mock_vision_retriever):
    return ViDoReEvaluatorBEIR(vision_retriever=mock_vision_retriever)


def test_init(evaluator):
    assert isinstance(evaluator.vision_retriever, BaseVisionRetriever)


def test_evaluate_dataset(evaluator, mock_beir_dataset):
    metrics = evaluator.evaluate_dataset(
        ds=mock_beir_dataset,
        batch_query=2,
        batch_passage=2,
    )

    assert isinstance(metrics, dict)
    assert "ndcg_at_1" in metrics
    assert "map_at_1" in metrics
    assert "recall_at_1" in metrics
    assert "precision_at_1" in metrics
    assert "mrr_at_1" in metrics


def test_evaluate_dataset_with_bm25(mock_bm25_retriever, mock_beir_dataset):
    evaluator = ViDoReEvaluatorBEIR(vision_retriever=mock_bm25_retriever)
    metrics = evaluator.evaluate_dataset(
        ds=mock_beir_dataset,
        batch_query=2,
        batch_passage=2,
    )

    assert isinstance(metrics, dict)
    assert "ndcg_at_1" in metrics
    assert "map_at_1" in metrics
    assert "recall_at_1" in metrics
    assert "precision_at_1" in metrics
    assert "mrr_at_1" in metrics


def test_get_retrieval_results_keeps_negative_scores(evaluator):
    # Single-vector retrievers (cosine / dot product) can score every page below 0.
    scores = torch.tensor([[-0.1, -0.4, -0.5, -0.7]])

    results = evaluator._get_retrieval_results(
        query_ids=["q"],
        passage_ids=["d0", "d1", "d2", "d3"],
        scores=scores,
    )

    assert results["q"] == pytest.approx({"d0": -0.1, "d1": -0.4, "d2": -0.5, "d3": -0.7})
    assert max(results["q"], key=results["q"].get) == "d0"


def test_get_retrieval_results_takes_max_over_duplicate_passage_ids(evaluator):
    scores = torch.tensor([[-0.6, -0.2, -0.9]])

    results = evaluator._get_retrieval_results(
        query_ids=["q"],
        passage_ids=["d0", "d1", "d1"],
        scores=scores,
    )

    assert results["q"] == pytest.approx({"d0": -0.6, "d1": -0.2})
