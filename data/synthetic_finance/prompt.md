Write realistic English for a chat between a customer and a bank support agent.
Return an object keyed by the exact short IDs supplied as `id`, with one entry
for every input case. Follow the format for the case's `split` below.
The input is synthetic and provides the only facts you may use about the accounts
or transactions.

## Dialogue structure for `train`

- Return `before` (one or more turns), `focus` (the single target customer message),
  and `after` (the remaining turns). Use both `customer` and `agent` in `role`.
  Write 3–10 turns in total. Let the roles alternate where natural. Every turn
  contains one nonempty, single-line message.
- Give the target turn enough preceding context to be understood at that time.
  Vary chat openings, length, syntax, and the way the situation comes up. Use
  the case's `variation` as a starting point for the wording and context, keeping
  the topic and facts fixed. Avoid reusing a target message across cases.
- Use generic account descriptions and fictional facts. Never use full card or
  account numbers, credentials, personal identifiers, contact details, real bank
  names, or instructions to bypass verification. Keep scenario names and labels
  out of the dialogue. Do not write tool calls or tool results into the messages.

## Rare classes for training

- `negative` means dissatisfaction with the bank's service or how the issue was
  handled. A lost card or unexpected charge alone does not count as negative.
- `urgent` means a request to act sooner because there is a deadline or an
  immediate consequence. A serious-sounding topic alone does not count as urgent.
- Use both flags exactly as requested for the target message. For implicit cases,
  express the signal through the circumstances or the preceding exchange. Avoid
  `urgent`, `ASAP`, `immediately`, `right away`, `right now`, `cannot wait`, `can't wait`,
  `unacceptable`, `furious`, `terrible`, `ridiculous` and words starting with `frustrat`
  or `annoy` in the target message. In explicit cases, state the signal clearly
  with varied wording. Keep the rest of the dialogue plausible.
- For an escalation route, the agent can acknowledge the concern and offer a
  handoff. Do not claim a banking operation has already been completed or promise
  to perform high-risk operations without confirming authority.

## Statement and transaction tool checks (`tool_checks`)

- Output only a `request` string per case. It is a direct
  request to get a statement, search transaction
  history, or sum expenses. A passing mention of a statement, a disputed charge,
  checking the balance, or a request to make a transfer does not qualify.
- Include the supplied `merchant` or `category` verbatim when present. Do not
  mention accounts, periods, relative dates, deadlines, triggers, transaction
  amounts, additional actions, or results. The scenario runner appends the
  correct account and period at the right turn and handles missing details.
- Use one sentence and vary the phrasing between cases. Interpret `variation`
  only as guidance for phrasing. Keep the customer neutral and unhurried.

Return only the structured JSON requested by the schema. The `dialogues` object
uses the short case IDs as keys. Do not add labels, explanations, or extra fields.
