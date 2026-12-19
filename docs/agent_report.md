# Agent Report

## Rule Table (Reason Stage)

`run_agent(message, session)` executes **Perceive → Reason → Act → Observe** in order using `RULE_TABLE` in `src/agent.py`:

| Rule   | Condition                                                     | Tools / Action                                                         | Observe Output                                    |
|:-------|:--------------------------------------------------------------|:-----------------------------------------------------------------------|:--------------------------------------------------|
| R1     | Empty or whitespace message                                   | None (`refuse`)                                                        | Polite prompt for message                         |
| R2     | Malformed order ID (not `ORD` + 6 digits)                     | None (`refuse`)                                                        | Polite `ORD` + 6 digits format help               |
| R3     | Memory question (no order ID)                                 | None (`memory_lookup`)                                                 | `[MEMORY]` first -> `mock_llm`                    |
| R4     | Valid order ID (any class), or remembered ID for delay/credit | `get_order_details`, `check_delay_compensation`, `predict_refund_risk` | Stop if missing; else `P01` summary -> `mock_llm` |
| R5     | Policy / general care question (class path)                   | `search_policy`                                                        | Top-3 if `>= 0.22` else `[]` -> `mock_llm`        |

- **Class-label override:** Short order queries like `"Check order ORD000266"` classify as `wrong_or_missing_item`, so `R4` triggers on any valid `ORD` + 6-digit ID (or a remembered ID for lateness/compensation) regardless of predicted class; the class label only steers `R5`.
- **Early stop on unknown ID:** `Act` executes `R4` step-by-step and breaks immediately if `get_order_details` returns `{"error": ...}`, avoiding extra calls to `check_delay_compensation` or `predict_refund_risk`.

## Validation Behaviour

| Case                         | Input                   | Tool Calls          | Answer                                                                                                                                  |
|:-----------------------------|:------------------------|:--------------------|:----------------------------------------------------------------------------------------------------------------------------------------|
| Empty / whitespace message   | '   '                   | None (0)            | Please enter a non-empty message with your order ID or question so I can help.                                                          |
| Malformed order ID           | 'Check order ORD00026'  | None (0)            | Order ID 'ORD00026' is malformed. Please provide an order ID starting with 'ORD' followed by exactly 6 digits (for example, ORD000266). |
| Unknown well-formed order ID | 'Check order ORD999999' | `get_order_details` | Sorry, order ORD999999 was not found in our records. Please double-check the order ID and try again. [ORDER]                            |

- **Unknown ID trace:** `get_order_details('ORD999999')` runs once, returns `{"error": "Order 'ORD999999' not found."}`, and stops before any other tool call.
