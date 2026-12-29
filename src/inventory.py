"""Inventory Optimization and Stockout Prevention Engine.

Provides algorithms for:
- Statistical Safety Stock (SS) calculation
- Reorder Point (ROP) calculation
- Stockout Risk Evaluation & Alert Severity Matrix
- Days of Supply & Reorder Quantity recommendations
"""

import math
from typing import Dict, Any


# Standard Normal Z-table values for target Service Levels
SERVICE_LEVEL_Z_FACTORS = {
    0.90: 1.28,
    0.95: 1.65,
    0.98: 2.05,
    0.99: 2.33,
    0.999: 3.09,
}


def calculate_safety_stock(
    daily_demand_mean: float,
    daily_demand_std: float,
    lead_time_days: float = 7.0,
    lead_time_std_days: float = 1.0,
    service_level: float = 0.95,
) -> float:
    """Calculates Safety Stock accounting for demand and lead time variability.

    Formula:
        SS = Z * sqrt(L * sigma_D^2 + D^2 * sigma_L^2)

    Args:
        daily_demand_mean: Average daily forecasted demand (D).
        daily_demand_std: Standard deviation of daily demand (sigma_D).
        lead_time_days: Average supplier delivery lead time in days (L).
        lead_time_std_days: Standard deviation of supplier lead time (sigma_L).
        service_level: Desired cycle service level (e.g., 0.95 for 95%).

    Returns:
        Recommended safety stock units (rounded up).
    """
    z = SERVICE_LEVEL_Z_FACTORS.get(service_level, 1.65)
    
    # Combined variance: lead time demand variance + lead time variance
    demand_variance = lead_time_days * (daily_demand_std ** 2)
    lead_time_variance = (daily_demand_mean ** 2) * (lead_time_std_days ** 2)
    combined_std = math.sqrt(demand_variance + lead_time_variance)
    
    safety_stock = z * combined_std
    return max(0.0, float(math.ceil(safety_stock)))


def calculate_reorder_point(
    daily_demand_mean: float,
    safety_stock: float,
    lead_time_days: float = 7.0,
) -> float:
    """Calculates the Reorder Point (ROP).

    Formula:
        ROP = (Daily Demand Mean * Lead Time) + Safety Stock
    """
    lead_time_demand = daily_demand_mean * lead_time_days
    rop = lead_time_demand + safety_stock
    return max(0.0, float(math.ceil(rop)))


def evaluate_stockout_risk(
    current_stock: float,
    daily_demand_mean: float,
    daily_demand_std: float,
    lead_time_days: float = 7.0,
    lead_time_std_days: float = 1.0,
    service_level: float = 0.95,
) -> Dict[str, Any]:
    """Evaluates the inventory status and stockout risk for a SKU.

    Args:
        current_stock: Current on-hand inventory level.
        daily_demand_mean: Forecasted average daily demand.
        daily_demand_std: Volatility (standard deviation) of daily demand.
        lead_time_days: Expected replenishment lead time.
        lead_time_std_days: Supplier lead time uncertainty.
        service_level: Target order fulfillment service level.

    Returns:
        Dictionary with stockout risk metrics, severity, and action recommendations.
    """
    daily_demand_mean = max(0.0, daily_demand_mean)
    daily_demand_std = max(0.0, daily_demand_std)

    ss = calculate_safety_stock(
        daily_demand_mean=daily_demand_mean,
        daily_demand_std=daily_demand_std,
        lead_time_days=lead_time_days,
        lead_time_std_days=lead_time_std_days,
        service_level=service_level,
    )
    rop = calculate_reorder_point(
        daily_demand_mean=daily_demand_mean,
        safety_stock=ss,
        lead_time_days=lead_time_days,
    )

    # Days of supply remaining
    days_of_supply = current_stock / daily_demand_mean if daily_demand_mean > 0 else float("inf")

    # Determine risk severity & action
    if current_stock <= 0:
        severity = "OUT_OF_STOCK"
        action = "CRITICAL: Item is currently out of stock. Immediate emergency PO required."
        reorder_needed = True
    elif current_stock < (0.5 * ss):
        severity = "CRITICAL_STOCKOUT_RISK"
        action = "URGENT: Stock has severely breached safety buffer. Expedite replenishment."
        reorder_needed = True
    elif current_stock <= rop:
        severity = "REORDER_WARNING"
        action = "ACTION: Current stock has fallen below Reorder Point. Place standard purchase order."
        reorder_needed = True
    elif current_stock > (3.0 * rop) and rop > 0:
        severity = "OVERSTOCKED"
        action = "NOTICE: High inventory level relative to demand. Consider holding off orders."
        reorder_needed = False
    else:
        severity = "HEALTHY"
        action = "NORMAL: Inventory levels are sufficient to satisfy lead-time demand."
        reorder_needed = False

    # Suggested reorder quantity (covers lead time + 14-day cycle stock)
    cycle_days = 14.0
    suggested_order_qty = max(0.0, math.ceil((rop + (daily_demand_mean * cycle_days)) - current_stock)) if reorder_needed else 0.0

    return {
        "current_stock": float(current_stock),
        "daily_demand_forecast": round(daily_demand_mean, 2),
        "daily_demand_std": round(daily_demand_std, 2),
        "lead_time_days": float(lead_time_days),
        "safety_stock": ss,
        "reorder_point": rop,
        "days_of_supply": round(days_of_supply, 1) if not math.isinf(days_of_supply) else 999.0,
        "reorder_needed": reorder_needed,
        "severity": severity,
        "action_recommendation": action,
        "suggested_order_quantity": suggested_order_qty,
    }

