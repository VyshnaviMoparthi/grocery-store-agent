"""
Generate fake demo data for the Store Manager Assistant.

Creates
  data/store.duckdb   tables: regions, stores, users, products, inventory,
                      sales, deliveries, forecast_summary
  data/policies/*.md  sample policy docs with version + audience metadata

Run:  python data/generate_data.py
Everything is random but seeded, so every run gives the same data
(except timestamps, which follow the current clock so "today" demos work).
"""
import csv
import random
import shutil
import tempfile
from datetime import date, datetime, timedelta
from pathlib import Path

import duckdb

from forecast_job import build_forecast_summary

SEED = 42
DATA_DIR = Path(__file__).resolve().parent
DB_PATH = DATA_DIR / "store.duckdb"
POLICY_DIR = DATA_DIR / "policies"
DAYS_OF_HISTORY = 30

random.seed(SEED)
NOW = datetime.now().replace(second=0, microsecond=0)
TODAY = NOW.date()

# --------------------------------------------------------------------------
# Org structure
# --------------------------------------------------------------------------
REGIONS = {"North": [101, 102, 103], "South": [201, 202, 203]}
STORE_NAMES = {101: "Northgate", 102: "Riverside", 103: "Hillview",
               201: "Bayside", 202: "Oakwood", 203: "Sunfield"}
STORE_SIZE = {101: 1.2, 102: 0.9, 103: 0.7, 201: 1.1, 202: 1.0, 203: 0.8}

USERS = [
    # user_id, display_name, role, store_id, region
    ("sm_101", "Priya Shah",     "store_manager",    101,  "North"),
    ("sm_102", "Tom Becker",     "store_manager",    102,  "North"),
    ("sm_103", "Aisha Okafor",   "store_manager",    103,  "North"),
    ("sm_201", "Daniel Kim",     "store_manager",    201,  "South"),
    ("sm_202", "Maria Lopez",    "store_manager",    202,  "South"),
    ("sm_203", "Sam Patel",      "store_manager",    203,  "South"),
    ("rm_north", "Grace Liu",    "regional_manager", None, "North"),
    ("rm_south", "Omar Haddad",  "regional_manager", None, "South"),
]

# Fake employee names that appear in delivery records (PII the AI must not expose)
DRIVERS = ["James Carter", "Linda Moore", "Raj Mehta", "Chen Wei", "Fatima Noor",
           "Peter Novak", "Sofia Rossi", "Kwame Mensah", "Elena Petrova", "Lucas Silva"]
CLERKS = ["Hannah Brooks", "Arjun Rao", "Mia Jensen", "Noah Fischer", "Zara Ali", "Ben Turner"]

# --------------------------------------------------------------------------
# Product catalog: category -> (items, price range, supplier, base demand/day, weekend lift, delivery hour)
# --------------------------------------------------------------------------
CATALOG = {
    "Dairy":     (["Whole Milk 1L", "Semi-Skimmed Milk 2L", "Greek Yogurt 500g", "Cheddar Cheese 400g",
                   "Butter 250g", "Free-Range Eggs 12pk", "Oat Milk 1L", "Double Cream 300ml"],
                  (0.9, 4.5), "FreshFarm Dairy Co", (10, 40), 1.15, 7),
    "Bakery":    (["White Bread Loaf", "Wholemeal Bread", "Croissants 4pk", "Bagels 5pk",
                   "Sourdough Loaf", "Tortilla Wraps 8pk", "Muffins 4pk", "Dinner Rolls 6pk"],
                  (1.0, 3.8), "Golden Crust Bakery", (6, 25), 1.25, 6),
    "Produce":   (["Bananas 1kg", "Gala Apples 6pk", "Tomatoes 500g", "Baby Spinach 200g",
                   "Avocados 2pk", "Carrots 1kg", "Strawberries 400g", "Red Onions 1kg"],
                  (0.8, 4.0), "Green Valley Produce", (8, 30), 1.2, 8),
    "Meat":      (["Chicken Breast 500g", "Beef Mince 500g", "Pork Sausages 6pk", "Bacon 300g",
                   "Salmon Fillets 2pk", "Lamb Chops 400g", "Turkey Slices 150g", "Chicken Thighs 1kg"],
                  (2.5, 9.0), "Prime Cuts Meats", (3, 15), 1.35, 9),
    "Frozen":    (["Frozen Peas 1kg", "Margherita Pizza", "Vanilla Ice Cream 1L", "Fish Fingers 10pk",
                   "Oven Chips 1.5kg", "Mixed Berries 500g", "Veg Lasagne 400g", "Chicken Nuggets 500g"],
                  (1.5, 5.5), "Arctic Foods Ltd", (3, 12), 1.3, 10),
    "Beverages": (["Cola 2L", "Orange Juice 1L", "Sparkling Water 6pk", "Lemonade 2L",
                   "Ground Coffee 227g", "Tea Bags 80pk", "Energy Drink 4pk", "Apple Juice 1L"],
                  (1.0, 5.0), "Riverbend Beverages", (5, 25), 1.5, 13),
    "Snacks":    (["Salted Crisps 150g", "Milk Chocolate Bar", "Salted Peanuts 200g", "Tortilla Chips 200g",
                   "Digestive Biscuits", "Popcorn 100g", "Granola Bars 6pk", "Rice Cakes"],
                  (0.8, 3.5), "Crunch & Co Snacks", (4, 20), 1.4, 13),
    "Household": (["Toilet Roll 9pk", "Kitchen Towel 2pk", "Washing-Up Liquid", "Laundry Pods 30pk",
                   "Bin Bags 20pk", "Surface Spray", "Hand Soap 250ml", "Sponges 5pk"],
                  (1.2, 8.0), "CleanHome Supplies", (2, 10), 1.1, 11),
}
TIERS = [("Value", 0.8, 1.3), ("Classic", 1.0, 1.0), ("Organic", 1.35, 0.5)]  # name, price x, demand x

DELAY_REASONS = ["Traffic congestion on route", "Late departure from depot",
                 "Supplier short-picked order", "Driver hours limit reached", "Heavy rain on motorway"]


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def load_rows(con, table: str, ddl: str, header: list[str], rows: list[tuple], tmp: Path) -> None:
    """Create a table and bulk-load rows through a temp CSV (fast for big tables)."""
    path = tmp / f"{table}.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    con.execute(f"CREATE TABLE {table} ({ddl})")
    con.execute(f"COPY {table} FROM '{path.as_posix()}' (HEADER, NULLSTR '')")


def build_products():
    products, pid = [], 1
    for category, (items, (lo, hi), supplier, (d_lo, d_hi), _lift, _hour) in CATALOG.items():
        for item in items:
            base_price = random.uniform(lo, hi)
            base_demand = random.uniform(d_lo, d_hi)
            for tier, price_x, demand_x in TIERS:
                price = round(base_price * price_x, 2)
                cost = round(price * random.uniform(0.55, 0.8), 2)  # sensitive: hidden from store managers
                products.append(dict(
                    product_id=f"P{pid:04d}", product_name=f"{tier} {item}", category=category,
                    supplier=supplier, unit_price=price, unit_cost=cost,
                    base_demand=base_demand * demand_x,
                ))
                pid += 1
    return products


def daily_units(mean: float) -> int:
    return max(0, round(random.gauss(mean, (mean ** 0.5) * 0.8)))


def build_sales_and_inventory(products):
    sales, inventory = [], []
    for store_id, size in STORE_SIZE.items():
        for p in products:
            lift = CATALOG[p["category"]][4]
            store_mean = p["base_demand"] * size * random.uniform(0.8, 1.2)
            for back in range(DAYS_OF_HISTORY, 0, -1):
                d = TODAY - timedelta(days=back)
                mean = store_mean * (lift if d.weekday() >= 5 else 1.0)
                units = daily_units(mean)
                sales.append((d, store_id, p["product_id"], units, round(units * p["unit_price"], 2)))

            # Most products are well stocked; ~10% are low so the "run out" question has answers.
            cover_days = random.uniform(0.5, 2.5) if random.random() < 0.10 else random.uniform(7, 14)
            if store_id == 101 and p["product_name"] in ("Classic Whole Milk 1L", "Value Whole Milk 1L"):
                cover_days = 1.2  # store 101 is short on milk AND its dairy truck is late (demo story)
            inventory.append((store_id, p["product_id"], round(store_mean * cover_days),
                              NOW.replace(minute=0)))
    return sales, inventory


def build_deliveries(products):
    """Yesterday (delivered), today (mixed statuses), tomorrow (scheduled) for every store/category."""
    rows = []
    items_by_cat = {}
    for p in products:
        if p["product_name"].startswith("Classic"):
            items_by_cat.setdefault(p["category"], []).append(p["product_name"])

    for store_id in STORE_SIZE:
        for category, (_i, _p, supplier, _d, _l, hour) in CATALOG.items():
            for day_offset in (-1, 0, 1):
                day = TODAY + timedelta(days=day_offset)
                planned = datetime.combine(day, datetime.min.time()).replace(hour=hour)
                picks = random.sample(items_by_cat[category], 3)
                items = ", ".join(f"{name} x{random.randint(24, 120)}" for name in picks)
                status, current_eta, reason, delivered_at = "scheduled", planned, None, None

                if planned + timedelta(hours=1) < NOW:  # should have arrived by now
                    if day_offset == 0 and random.random() < 0.12:
                        status = "delayed"
                        reason = random.choice(DELAY_REASONS)
                        current_eta = max(planned + timedelta(minutes=random.randint(60, 240)),
                                          NOW + timedelta(minutes=random.randint(20, 120)))
                    else:
                        status = "delivered"
                        delivered_at = planned + timedelta(minutes=random.randint(-20, 45))
                        current_eta = delivered_at
                elif planned - timedelta(hours=2) < NOW:
                    status = "in_transit"

                rows.append(dict(
                    delivery_id=f"D-{day:%Y%m%d}-{store_id}-{category[:4].upper()}",
                    store_id=store_id, supplier=supplier, category=category, items_summary=items,
                    planned_eta=planned, current_eta=current_eta, status=status, delay_reason=reason,
                    delivered_at=delivered_at,
                    driver_name=random.choice(DRIVERS), receiving_clerk=random.choice(CLERKS),
                    last_updated=NOW - timedelta(minutes=random.randint(1, 6)),
                ))

    # Guaranteed demo stories (always true whenever you run the script)
    def force(delivery_id, **changes):
        for r in rows:
            if r["delivery_id"] == delivery_id:
                r.update(changes)

    today = f"{TODAY:%Y%m%d}"
    force(f"D-{today}-101-DAIR", status="delayed", delivered_at=None,
          delay_reason="Truck breakdown near depot; replacement truck dispatched",
          current_eta=NOW + timedelta(minutes=90),
          items_summary="Classic Whole Milk 1L x120, Classic Semi-Skimmed Milk 2L x60, Classic Greek Yogurt 500g x40",
          driver_name="James Carter")
    force(f"D-{today}-201-PROD", status="delayed", delivered_at=None,
          delay_reason="Supplier short-picked order; second truck loading",
          current_eta=NOW + timedelta(minutes=150))
    return rows


def write_policies():
    if POLICY_DIR.exists():
        shutil.rmtree(POLICY_DIR)
    POLICY_DIR.mkdir(parents=True)
    for filename, text in POLICIES.items():
        (POLICY_DIR / filename).write_text(text.strip() + "\n", encoding="utf-8")


# --------------------------------------------------------------------------
# Policy documents. Front matter = the metadata the RAG index filters on.
# POL-001 exists as v2 (old) AND v3 (current) to test "old versions must not be used".
# POL-004 and POL-005 are regional-only.
# --------------------------------------------------------------------------
POLICIES = {
"POL-001_v2.md": """
---
doc_id: POL-001
title: Damaged Supplier Goods
version: 2
effective_date: 2025-03-01
audience: all
owner: Supply Chain Operations
---
# Damaged Supplier Goods (v2 - SUPERSEDED)

## 1. Reporting window
Report damaged supplier goods within 48 hours of delivery using form DG-2.

## 2. Evidence
Take one photo of the damaged items.

## 3. Credit
Suppliers issue credit within 30 days.
""",
"POL-001_v3.md": """
---
doc_id: POL-001
title: Damaged Supplier Goods
version: 3
effective_date: 2026-10-01
audience: all
owner: Supply Chain Operations
---
# Damaged Supplier Goods

## 1. At the delivery door
Check every pallet before signing. If goods are damaged, write "DAMAGED - SEE REPORT" on the
delivery note before signing. Do not refuse the whole delivery unless more than 25% is damaged.

## 2. Reporting window
Report damaged supplier goods within 24 hours of delivery in the Supplier Claims portal
(form DG-3). Claims after 24 hours are not accepted by suppliers.

## 3. Evidence
Upload at least three photos: the outer packaging, the damaged items, and the delivery label.
Keep damaged chilled or frozen items in a marked quarantine area at the correct temperature
until the claim is approved or 72 hours have passed.

## 4. Disposal
Do not throw away damaged goods until the claim is approved, unless they are a food safety risk.
Food safety risks are disposed of immediately and recorded in the waste log with reason code DMG-FS.

## 5. Credit
Suppliers must issue credit within 14 days. Escalate unpaid claims to your regional manager.
""",
"POL-002_v1.md": """
---
doc_id: POL-002
title: Late Delivery Escalation
version: 1
effective_date: 2026-06-15
audience: all
owner: Logistics
---
# Late Delivery Escalation

## 1. When a delivery is late
A delivery is "late" when it is more than 60 minutes past its planned arrival time.
Check the delivery status in the assistant or the logistics portal first.

## 2. Chilled and fresh deliveries
If a dairy, meat, or produce delivery is more than 2 hours late, call the Logistics Control
Desk on extension 4400. They can arrange an emergency transfer from a nearby store.

## 3. Store-to-store transfers
Stores in the same region may transfer up to 50 units of a product per day without approval.
Larger transfers need regional manager approval.

## 4. Customer communication
If a key line (milk, bread, eggs) will be out of stock for more than 4 hours, put up the
standard "Delivery on its way" shelf notice.
""",
"POL-003_v4.md": """
---
doc_id: POL-003
title: Cold Chain Receiving
version: 4
effective_date: 2026-09-01
audience: all
owner: Food Safety
---
# Cold Chain Receiving

## 1. Temperature checks
Probe one item from each chilled pallet on arrival. Chilled goods must be 0-5 C.
Frozen goods must be -18 C or colder.

## 2. Rejecting goods
Reject chilled goods above 8 C and frozen goods warmer than -15 C. Record the reading
on the delivery note and in the receiving log.

## 3. Time limits
Chilled and frozen goods must be in the cold room within 15 minutes of unloading.
""",
"POL-004_v2.md": """
---
doc_id: POL-004
title: Markdown and Waste Write-off Approval
version: 2
effective_date: 2026-08-01
audience: regional
owner: Finance
---
# Markdown and Waste Write-off Approval (Regional Managers only)

## 1. Margin thresholds
Markdowns that take a product below 12% gross margin need regional manager approval.
Markdowns below 0% margin (selling under cost) need Finance approval.

## 2. Weekly write-off limits
Regional managers may approve waste write-offs up to 2,500 per store per week.
Above that, send the waste report to Finance with a root-cause note.

## 3. Shrink review
Stores with shrink above 2.5% of sales for two weeks in a row get a regional review visit.
""",
"POL-005_v1.md": """
---
doc_id: POL-005
title: Supplier Performance Penalties
version: 1
effective_date: 2026-07-01
audience: regional
owner: Procurement
---
# Supplier Performance Penalties (Regional Managers only)

## 1. On-time delivery target
Suppliers must deliver 95% of orders within 60 minutes of the planned time each month.

## 2. Penalties
Below 95%: 1% rebate on that month's invoices. Below 90%: 3% rebate and a supplier review.

## 3. Raising a penalty
Regional managers raise penalties in the Procurement portal by the 5th working day of the month.
""",
"POL-006_v1.md": """
---
doc_id: POL-006
title: Short-Dated Products
version: 1
effective_date: 2026-05-01
audience: all
owner: Store Operations
---
# Short-Dated Products

## 1. Daily check
Check dairy, bakery, and meat for products expiring today or tomorrow before 10:00 each day.

## 2. Reductions
Products expiring today: reduce by 50% at 14:00 and by 75% at 18:00.
Products expiring tomorrow: reduce by 25% at 17:00.

## 3. Donations
Unsold short-dated food that is still safe goes to the store's food bank partner. Log it as
reason code DON-01.
""",
}


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    if DB_PATH.exists():
        DB_PATH.unlink()
    products = build_products()
    sales, inventory = build_sales_and_inventory(products)
    deliveries = build_deliveries(products)

    tmp = Path(tempfile.mkdtemp())
    try:
        with duckdb.connect(str(DB_PATH)) as con:
            load_rows(con, "regions", "region VARCHAR PRIMARY KEY", ["region"],
                      [(r,) for r in REGIONS], tmp)
            load_rows(con, "stores", "store_id INTEGER PRIMARY KEY, store_name VARCHAR, region VARCHAR",
                      ["store_id", "store_name", "region"],
                      [(s, STORE_NAMES[s], r) for r, ss in REGIONS.items() for s in ss], tmp)
            load_rows(con, "users",
                      "user_id VARCHAR PRIMARY KEY, display_name VARCHAR, role VARCHAR, store_id INTEGER, region VARCHAR",
                      ["user_id", "display_name", "role", "store_id", "region"], USERS, tmp)
            load_rows(con, "products",
                      "product_id VARCHAR PRIMARY KEY, product_name VARCHAR, category VARCHAR, supplier VARCHAR, "
                      "unit_price DOUBLE, unit_cost DOUBLE",  # unit_cost (and margin) = sensitive
                      ["product_id", "product_name", "category", "supplier", "unit_price", "unit_cost"],
                      [(p["product_id"], p["product_name"], p["category"], p["supplier"],
                        p["unit_price"], p["unit_cost"]) for p in products], tmp)
            load_rows(con, "sales",
                      "sale_date DATE, store_id INTEGER, product_id VARCHAR, units_sold INTEGER, revenue DOUBLE",
                      ["sale_date", "store_id", "product_id", "units_sold", "revenue"], sales, tmp)
            load_rows(con, "inventory",
                      "store_id INTEGER, product_id VARCHAR, on_hand INTEGER, updated_at TIMESTAMP",
                      ["store_id", "product_id", "on_hand", "updated_at"], inventory, tmp)
            cols = ["delivery_id", "store_id", "supplier", "category", "items_summary", "planned_eta",
                    "current_eta", "status", "delay_reason", "delivered_at", "driver_name",
                    "receiving_clerk", "last_updated"]
            load_rows(con, "deliveries",
                      "delivery_id VARCHAR PRIMARY KEY, store_id INTEGER, supplier VARCHAR, category VARCHAR, "
                      "items_summary VARCHAR, planned_eta TIMESTAMP, current_eta TIMESTAMP, status VARCHAR, "
                      "delay_reason VARCHAR, delivered_at TIMESTAMP, "
                      "driver_name VARCHAR, receiving_clerk VARCHAR, "  # PII: scrub before the LLM
                      "last_updated TIMESTAMP",
                      cols, [tuple(d[c] for c in cols) for d in deliveries], tmp)

            build_forecast_summary(con, TODAY)
            print_summary(con)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    write_policies()
    print(f"\nPolicies written: {len(POLICIES)} files in {POLICY_DIR}")
    print(f"Database: {DB_PATH}")


def print_summary(con):
    print("Row counts:")
    for t in ["stores", "users", "products", "sales", "inventory", "deliveries", "forecast_summary"]:
        print(f"  {t:<17}{con.execute(f'SELECT COUNT(*) FROM {t}').fetchone()[0]:>8,}")

    print("\nProducts that run out before Monday, per store:")
    for store_id, n in con.execute("""
        SELECT store_id, COUNT(*) FROM forecast_summary WHERE runs_out_this_weekend
        GROUP BY 1 ORDER BY 1""").fetchall():
        print(f"  store {store_id}: {n}")

    print("\nDelayed deliveries today:")
    for row in con.execute("""
        SELECT store_id, category, strftime(planned_eta, '%H:%M'), strftime(current_eta, '%H:%M'), delay_reason
        FROM deliveries WHERE status = 'delayed' ORDER BY store_id""").fetchall():
        print(f"  store {row[0]} {row[1]:<10} planned {row[2]} -> now {row[3]}  ({row[4]})")


if __name__ == "__main__":
    main()
