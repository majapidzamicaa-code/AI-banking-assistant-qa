
from app.banking_chatbot import chatbot
from deepeval.test_case import LLMTestCase
from deepeval.metrics import AnswerRelevancyMetric
from deepeval import evaluate

def test_answer_relevancy():
    query = "What is a personal loan?"
    answer = chatbot(query)

    test_case = LLMTestCase(
        input=query, 
        actual_output=answer
    )

    answer_relevancy = AnswerRelevancyMetric (
        threshold=0.8,
        model="gpt-4.1",
        include_reason=True
    )

    result = evaluate ([test_case], [answer_relevancy])

def test_irrelevant_answer():

    query = "What is a personal loan?"

    answer = "Paris is the capital of France."

    test_case = LLMTestCase(
        input=query,
        actual_output=answer
    )

    answer_relevancy = AnswerRelevancyMetric(
        threshold=0.8,
        model="gpt-4.1",
        include_reason=True
    )

    answer_relevancy.measure(test_case)

    print("Score:", answer_relevancy.score)
    print("Reason:", answer_relevancy.reason)

    assert answer_relevancy.score < 0.8