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

## Scripted Session (12 Turns)

| Turn   | User Text                                                     | Tools Called                                                           | Win / Total   | Dropped   | Recalled                  |
|:-------|:--------------------------------------------------------------|:-----------------------------------------------------------------------|:--------------|:----------|:--------------------------|
| T01    | Hi, I am Aarav from Pune.                                     | `search_policy`                                                        | 12 / 12       | No        | None                      |
| T02    | My order ORD000266 was very late.                             | `get_order_details`, `check_delay_compensation`, `predict_refund_risk` | 49 / 49       | No        | T1 (0.1524)               |
| T03    | Will I get any compensation for it?                           | `get_order_details`, `check_delay_compensation`, `predict_refund_risk` | 87 / 87       | No        | T2 (0.1132), T1 (0.0451)  |
| T04    | Also what is the refund timeline for UPI?                     | `search_policy`                                                        | 142 / 142     | No        | T2 (0.2707), T3 (0.2178)  |
| T05    | Can I use two promo codes next time?                          | `search_policy`                                                        | 132 / 181     | Yes       | T2 (0.2399), T3 (0.1533)  |
| T06    | How do I change my registered mobile number?                  | `search_policy`                                                        | 141 / 228     | Yes       | T5 (0.2203), T2 (0.1347)  |
| T07    | Do Gold members get free delivery?                            | `get_order_details`, `check_delay_compensation`, `predict_refund_risk` | 123 / 265     | Yes       | T2 (0.1921), T3 (0.1879)  |
| T08    | The app freezes on the cart page.                             | `search_policy`                                                        | 127 / 308     | Yes       | T2 (0.1882), T7 (0.1296)  |
| T09    | What is the cancellation fee after the restaurant accepts?    | `search_policy`                                                        | 134 / 362     | Yes       | T4 (0.3241), T7 (0.3065)  |
| T10    | Is Cash on Delivery allowed for a 2500 rupee order?           | `search_policy`                                                        | 142 / 407     | Yes       | T7 (0.4200), T9 (0.2303)  |
| T11    | Remind me which order I complained about and what is my name? | None (0)                                                               | 122 / 430     | Yes       | T2 (0.4922), T3 (0.1880)  |
| T12    | What did I ask earlier about changing my number?              | None (0)                                                               | 145 / 453     | Yes       | T6 (0.5552), T11 (0.3059) |

### Full Answers

- **T01:** No policy found for this question.
- **T02:** Order ORD000266 (Bengaluru, Gold, UPI, INR 406) took 134 minutes vs 30 promised (delay of 104 minutes); delay compensation is INR 100 under P01 (refund risk 0.7854, high risk: True). [P01]
- **T03:** Order ORD000266 (Bengaluru, Gold, UPI, INR 406) took 134 minutes vs 30 promised (delay of 104 minutes); delay compensation is INR 100 under P01 (refund risk 0.7854, high risk: True). [P01]
- **T04:** Refund Timelines: Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02]
- **T05:** Promo Codes and Discounts: Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers. [P08]
- **T06:** Account and Mobile Number Changes: The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09]
- **T07:** Order ORD000266 (Bengaluru, Gold, UPI, INR 406) took 134 minutes vs 30 promised (delay of 104 minutes); delay compensation is INR 100 under P01 (refund risk 0.7854, high risk: True). [P01]
- **T08:** App Problems: For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number. [P10]
- **T09:** Order Cancellation: An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled. [P07]
- **T10:** Cash on Delivery Rules: Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option. [P06]
- **T11:** Saved customer facts - name: Aarav, city: Pune, order_id: ORD000266. [MEMORY]
- **T12:** In turn 6, you asked: How do I change my registered mobile number? [MEMORY]

- **Turn 3 (remembered order):** No order ID was given, so `R4` reused `ORD000266` from key facts and returned the 104-minute delay and INR 100 `[P01]` compensation.
- **Turn 11 (key facts after truncation):** Older turns were dropped from the buffer view starting at Turn 5 (window `122` / total `430` tokens at Turn 11), and key facts still returned `Aarav`, `Pune`, and `ORD000266`.
- **Turn 12 (vector recall):** Recalled **turn 6** with cosine similarity **0.5552** (`"How do I change my registered mobile number?"`).
- **Turn 7 note:** Classified weakly as `late_delivery` (`0.3261`), which combined with remembered `ORD000266` triggered `R4` instead of `R5` (`P11`).

## Scenario Evaluation (8 Single-Message Runs)

|   # | Message                                         | Tools Called                                                           | Delay   | Compensation   | Policy            | Matches Expected   |
|----:|:------------------------------------------------|:-----------------------------------------------------------------------|:--------|:---------------|:------------------|:-------------------|
|   1 | ORD000266 was delivered so late, what do I get? | `get_order_details`, `check_delay_compensation`, `predict_refund_risk` | 104 min | INR 100        | P01               | Yes                |
|   2 | Order ORD000047 arrived late                    | `get_order_details`, `check_delay_compensation`, `predict_refund_risk` | 58 min  | INR 50         | P01               | Yes                |
|   3 | ORD000009 reached after a long wait             | `get_order_details`, `check_delay_compensation`, `predict_refund_risk` | 30 min  | INR 50         | P01               | Yes                |
|   4 | ORD000001 was a bit late                        | `get_order_details`, `check_delay_compensation`, `predict_refund_risk` | 29 min  | INR 0          | P01               | Yes                |
|   5 | ORD000002 was fine, just checking the status    | `get_order_details`, `check_delay_compensation`, `predict_refund_risk` | 8 min   | INR 0          | P01               | Yes                |
|   6 | ORD999999 never reached me                      | `get_order_details`                                                    | N/A     | N/A            | ORDER (not found) | Yes                |
|   7 | Where is ORD00026?                              | None (0)                                                               | N/A     | N/A            | Refusal           | Yes                |
|   8 | How long does a card refund take?               | `search_policy`                                                        | N/A     | N/A            | P02               | Yes                |

- **Result:** 8/8 scenarios matched expected tool calls, delays, compensation amounts, refusals, and policy citations (`P01`/`P02`).

## Single Agent or Several

I built a single agent because this app only has four small, read-only tools and five simple routing rules (`R1`–`R5`).
Keeping everything in one `Perceive -> Reason -> Act -> Observe` loop avoids handoff bugs, extra latency, and duplicated memory code.
I would split it into multiple agents once the app needs real write actions (issuing refunds, cancelling orders), strict approval gates, or separate teams owning different rules.
Another trigger is prompt overload — when too many tools, policies, or long logs start hurting routing accuracy or slowing down one agent.
In a multi-agent setup, **Router Agent** classifies the ticket, extracts and validates `order_id`, and hands `{message, category, order_id, memory_context}` to the chosen specialist.
**Order & Risk Agent** runs `get_order_details`, `check_delay_compensation`, and `predict_refund_risk`, then hands `{order_details, delay_min, compensation_inr, risk_score}` to the final responder or escalation step.
**Policy Agent** searches `P01`–`P12`, applies `MIN_SCORE`, and hands verified `[Pxx]` chunks (or `INSUFFICIENT_CONTEXT`) forward.
**Response / Escalation Agent** turns the handoff data into a cited reply under 80 words or flags high-risk and unresolved cases for human review (per `P12`).
