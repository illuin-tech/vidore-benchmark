import pytest
import torch
from datasets import Dataset
from PIL import Image

from vidore_benchmark.evaluation.vidore_evaluators.vidore_evaluator_qa import ViDoReEvaluatorQA
from vidore_benchmark.retrievers.base_vision_retriever import BaseVisionRetriever


@pytest.fixture
def mock_qa_dataset():
    return Dataset.from_dict(
        {
            "query": ["query1", "query2", "query1", None],
            "image": [Image.new("RGB", (10, 10)) for _ in range(4)],
            "text_description": ["desc1", "desc2", "desc3", "desc4"],
            "image_filename": ["img1.jpg", "img2.jpg", "img3.jpg", "img4.jpg"],
        }
    )


@pytest.fixture
def evaluator(mock_vision_retriever):
    return ViDoReEvaluatorQA(vision_retriever=mock_vision_retriever)


def test_init(evaluator):
    assert isinstance(evaluator.vision_retriever, BaseVisionRetriever)


def test_evaluate_dataset(evaluator, mock_qa_dataset):
    metrics = evaluator.evaluate_dataset(
        ds=mock_qa_dataset,
        batch_query=2,
        batch_passage=2,
    )

    assert isinstance(metrics, dict)
    assert "ndcg_at_1" in metrics
    assert "map_at_1" in metrics
    assert "recall_at_1" in metrics
    assert "precision_at_1" in metrics
    assert "mrr_at_1" in metrics


def test_evaluate_dataset_with_bm25(mock_bm25_retriever, mock_qa_dataset):
    evaluator = ViDoReEvaluatorQA(vision_retriever=mock_bm25_retriever)
    metrics = evaluator.evaluate_dataset(
        ds=mock_qa_dataset,
        batch_query=2,
        batch_passage=2,
    )

    assert isinstance(metrics, dict)
    assert "ndcg_at_1" in metrics
    assert "map_at_1" in metrics
    assert "recall_at_1" in metrics
    assert "precision_at_1" in metrics


def test_get_relevant_docs_results_keeps_negative_scores(evaluator):
    ds = Dataset.from_dict(
        {
            "query": ["q0", "q1", "q2", "q3"],
            "image_filename": ["img0.jpg", "img1.jpg", "img2.jpg", "img3.jpg"],
        }
    )
    scores = torch.tensor([[-0.1, -0.4, -0.5, -0.7]])

    _, results = evaluator._get_relevant_docs_results(ds=ds, queries=["q0"], scores=scores)

    assert results["q0"] == pytest.approx({"img0.jpg": -0.1, "img1.jpg": -0.4, "img2.jpg": -0.5, "img3.jpg": -0.7})
    assert max(results["q0"], key=results["q0"].get) == "img0.jpg"
