"""Unit and contract tests for FastAPI Serving Layer."""

from src.api import (
    health_check,
    check_inventory,
    forecast_sku_demand,
    get_dashboard,
    SKUForecastRequest,
    InventoryCheckRequest,
)


def test_health_endpoint():
    result = health_check()
    assert result["status"] == "online"
    assert result["version"] == "1.0.0"


def test_dashboard_endpoint():
    response = get_dashboard()
    assert response.status_code == 200
    assert "Smart Demand Forecasting" in response.body.decode()


def test_inventory_check_endpoint():
    req = InventoryCheckRequest(
        stock_code="85123A",
        current_stock=25.0,
        daily_demand_mean=15.0,
        daily_demand_std=4.0,
        lead_time_days=7.0,
        lead_time_std_days=1.0,
        service_level=0.95,
    )
    result = check_inventory(req)
    assert result["stock_code"] == "85123A"
    assert "safety_stock" in result
    assert "reorder_point" in result
    assert "severity" in result
    assert result["reorder_needed"] is True
    assert result["suggested_order_quantity"] > 0


def test_forecast_sku_endpoint():
    req = SKUForecastRequest(
        stock_code="85123A",
        horizon_days=7,
        current_stock=100.0,
        lead_time_days=5.0,
        service_level=0.95,
    )
    result = forecast_sku_demand(req)
    assert result["stock_code"] == "85123A"
    assert len(result["daily_predictions"]) == 7
    assert result["total_forecasted_units"] > 0
    assert result["inventory_analysis"] is not None
    assert result["inventory_analysis"]["reorder_point"] > 0
