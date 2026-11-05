"""
Unit tests for the grounding check (no LLM, no database).
Run:  pytest tests/test_grounding.py -v
"""
import pytest

from assistant.grounding import check_grounding

DELIVERY = {"deliveries": [{
    "planned_time": "7:00 am", "eta_time": "7:50 pm", "current_eta": "2026-11-04 19:50",
    "minutes_late": 770, "late_by": "12 h 50 min", "minutes_since_update": 2,
}]}
STOCK = {"total_matching": 13, "as_of_time": "6:20 pm", "items": [
    {"product_name": "Value Whole Milk 1L", "on_hand": 23, "sells_per_weekday": 19.1,
     "unit_cost": 1.58, "unit_price": 2.56, "margin_pct": 38.3},
]}
POLICY = {"results": [{"text": "Report within 24 hours. Write-offs up to 2,500 per store. Below 0% margin."}]}


@pytest.mark.parametrize("answer", [
    "Your delivery should arrive around 7:50 pm, about 13 hours late (updated 2 min ago).",
    "It's running 12 h 50 min behind; the new ETA is 19:50.",
    "You have 23 left, selling about 19 a day.",
    "Cost is $1.58, price $2.56, so the margin is 38.3%.",
    "13 products are at risk. Here are the top 5 ... and 8 more.",      # small counts are allowed
    "Report damage within 24 hours. Limit is 2,500 per store; below 0% needs Finance.",
    "Forecast as of 6:20 pm.",
])
def test_grounded_answers_pass(answer):
    result = check_grounding(answer, [DELIVERY, STOCK, POLICY])
    assert result.ok, result.ungrounded


@pytest.mark.parametrize("answer,bad", [
    ("Your delivery should arrive around 9:15 pm.", "9:15"),            # invented time
    ("You have 57 left.", "57"),                                       # invented stock count
    ("The margin is 45.2%.", "45.2"),                                  # invented percentage
    ("Report damage within 48 hours.", "48"),                          # old policy value
    ("It costs $3.99.", "3.99"),                                       # invented price
])
def test_invented_numbers_are_caught(answer, bad):
    result = check_grounding(answer, [DELIVERY, STOCK, POLICY])
    assert not result.ok
    assert bad in result.ungrounded


def test_numbers_from_question_and_store_id_are_allowed():
    result = check_grounding("Store 101 cannot see store 201.", [], question="Show me store 201",
                             extra_known=[101.0])
    assert result.ok, result.ungrounded


def test_no_tools_means_big_numbers_are_flagged():
    assert not check_grounding("Sales were 4,200 units last week.", []).ok
