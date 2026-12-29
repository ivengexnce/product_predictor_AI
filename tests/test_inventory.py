"""Unit tests for Inventory Optimization & Stockout Engine."""

import pytest
from src.inventory import (
    calculate_safety_stock,
    calculate_reorder_point,
    evaluate_stockout_risk,
)


def test_safety_stock_basic():
    ss = calculate_safety_stock(
        daily_demand_mean=10.0,
        daily_demand_std=2.0,
        lead_time_days=4.0,
        lead_time_std_days=0.0,
        service_level=0.95,
    )
    # Z=1.65, sigma_L = sqrt(4 * 4) = 4. 1.65 * 4 = 6.6 -> ceil(6.6) = 7.0
    assert ss == 7.0


def test_safety_stock_zero_demand():
    ss = calculate_safety_stock(
        daily_demand_mean=0.0,
        daily_demand_std=0.0,
        lead_time_days=7.0,
    )
    assert ss == 0.0


def test_reorder_point_calculation():
    ss = 15.0
    rop = calculate_reorder_point(daily_demand_mean=10.0, safety_stock=ss, lead_time_days=5.0)
    # ROP = (10 * 5) + 15 = 65
    assert rop == 65.0


def test_stockout_risk_out_of_stock():
    risk = evaluate_stockout_risk(
        current_stock=0.0,
        daily_demand_mean=10.0,
        daily_demand_std=2.0,
        lead_time_days=5.0,
    )
    assert risk["severity"] == "OUT_OF_STOCK"
    assert risk["reorder_needed"] is True
    assert risk["suggested_order_quantity"] > 0


def test_stockout_risk_critical():
    # Safety stock ~ 15, ROP ~ 65
    # If current stock is 5 (which is < 0.5 * SS)
    risk = evaluate_stockout_risk(
        current_stock=5.0,
        daily_demand_mean=10.0,
        daily_demand_std=3.0,
        lead_time_days=5.0,
    )
    assert risk["severity"] == "CRITICAL_STOCKOUT_RISK"
    assert risk["reorder_needed"] is True


def test_stockout_risk_healthy():
    risk = evaluate_stockout_risk(
        current_stock=200.0,
        daily_demand_mean=10.0,
        daily_demand_std=2.0,
        lead_time_days=5.0,
    )
    assert risk["severity"] == "HEALTHY"
    assert risk["reorder_needed"] is False

